#!/usr/bin/env python3
"""
Script to generate frame-level phoneme alignments from a manifest file.

Usage:
    python generate_phoneme_alignments.py \
        --model_path stt_en_conformer_ctc_small.nemo \
        --manifest /mnt/diyo_data/datasets/svarah/test_manifest.json \
        --output_dir ./phoneme_alignments
"""

import argparse
import json
import os
from pathlib import Path
from typing import List, Tuple, Dict
import numpy as np
import torch

from nemo.collections.asr.models import ASRModel
from nemo.collections.asr.parts.utils.aligner_utils import (
    get_batch_variables,
    viterbi_decoding,
    add_t_start_end_to_utt_obj,
)
from nemo.utils import logging

try:
    from g2p_en import G2p
    G2P_AVAILABLE = True
except ImportError:
    G2P_AVAILABLE = False
    print("Warning: g2p_en not installed. Install with: pip install g2p-en")

try:
    from whisper.normalizers import EnglishTextNormalizer
    NORMALIZER_AVAILABLE = True
except ImportError:
    NORMALIZER_AVAILABLE = False
    print("Warning: whisper not installed. Text normalization will be limited. Install with: pip install openai-whisper")


class PhonemeAligner:
    """Generate frame-level phoneme alignments from audio and text"""
    
    def __init__(self, model_path: str, device: str = None):
        """Initialize the aligner with a NeMo model"""
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        logging.info(f"Loading model from: {model_path}")
        self.model = ASRModel.restore_from(restore_path=model_path, map_location=self.device)
        self.model.eval()
        
        # Initialize text normalizer
        if NORMALIZER_AVAILABLE:
            self.normalizer = EnglishTextNormalizer()
        else:
            self.normalizer = None
            logging.warning("Text normalizer not available. Using raw text.")
        
        # Initialize G2P converter
        if G2P_AVAILABLE:
            self.g2p = G2p()
        else:
            self.g2p = None
            logging.warning("G2P not available. Phoneme conversion will be limited.")
            logging.warning("Install with: pip install g2p-en")
    
    def normalize_text(self, text: str) -> str:
        """Normalize text using Whisper normalizer"""
        if self.normalizer is not None:
            try:
                normalized = self.normalizer(text)
                return normalized
            except Exception as e:
                logging.warning(f"Error normalizing text '{text}': {e}")
                return text.lower().strip()
        else:
            # Fallback: simple normalization
            return text.lower().strip()
    
    def text_to_phonemes(self, text: str) -> List[str]:
        """Convert text to phonemes using G2P"""
        # First normalize the text
        normalized_text = self.normalize_text(text)
        
        if self.g2p is None:
            # Fallback: return characters as phonemes
            logging.warning(f"G2P not available. Using character-level conversion for: {normalized_text}")
            return list(normalized_text.replace(' ', '|'))
        
        try:
            phonemes = self.g2p(normalized_text)
            # Filter out space markers but keep phonemes
            phonemes = [p for p in phonemes if p != ' ']
            if not phonemes:
                logging.warning(f"G2P returned empty phonemes for: {normalized_text}")
                return list(normalized_text.replace(' ', '|'))
            return phonemes
        except Exception as e:
            logging.warning(f"Error converting '{normalized_text}' to phonemes: {e}")
            return list(normalized_text.replace(' ', '|'))
    
    def tokens_to_text(self, token_ids: List[int]) -> str:
        """Convert token IDs to text"""
        if hasattr(self.model, 'tokenizer'):
            tokens = self.model.tokenizer.ids_to_tokens(token_ids)
            # Remove special tokens and join
            text = ''.join([t.replace('▁', ' ') if t.startswith('▁') else t for t in tokens])
            return text.strip()
        else:
            # Fallback: use character-level
            return ''.join([chr(t) if t < 256 else '' for t in token_ids])
    
    def align_tokens_to_phonemes(self, text: str, token_sequence: List[str]) -> List[Tuple[str, int, int]]:
        """
        Align tokens to phonemes.
        Returns: List of (phoneme, start_token_idx, end_token_idx) tuples
        """
        # Convert text to phonemes
        phonemes = self.text_to_phonemes(text)
        
        # Decode tokens to text segments
        token_texts = []
        for token in token_sequence:
            if token.startswith('▁'):
                token_texts.append(' ' + token[1:])
            else:
                token_texts.append(token)
        
        # Simple alignment: map tokens to phonemes based on character positions
        # This is a simplified approach - for better alignment, we'd need more sophisticated matching
        phoneme_alignments = []
        char_idx = 0
        phoneme_idx = 0
        
        for token_idx, token_text in enumerate(token_texts):
            token_chars = token_text.replace(' ', '')
            if len(token_chars) == 0:
                continue
            
            # Find phonemes that correspond to this token
            # This is approximate - we align based on character count
            token_phonemes = []
            start_phoneme_idx = phoneme_idx
            
            # Try to match phonemes to the token
            remaining_chars = len(token_chars)
            while remaining_chars > 0 and phoneme_idx < len(phonemes):
                # Each phoneme roughly corresponds to 1-3 characters
                phoneme_alignments.append((phonemes[phoneme_idx], token_idx, token_idx + 1))
                remaining_chars -= 1
                phoneme_idx += 1
                if phoneme_idx >= len(phonemes):
                    break
        
        return phoneme_alignments
    
    def get_frame_alignments(
        self, 
        audio_path: str, 
        text: str,
        batch_size: int = 1,
        frame_duration: float = None
    ) -> Dict:
        """Get frame-level token alignments for a single audio file"""
        # Get batch variables (log_probs, token_ids, etc.)
        # Convert frame_duration from seconds to the format expected by get_batch_variables
        # (which expects seconds, but the logging in NeMo shows it incorrectly as ms)
        log_probs_batch, y_batch, T_batch, U_batch, utt_obj_batch, output_timestep_duration = get_batch_variables(
            audio=[audio_path],
            model=self.model,
            segment_separators=None,  # Don't split into segments
            gt_text_batch=[text],
            output_timestep_duration=frame_duration,  # Pass frame_duration if provided
        )
        
        # Log the actual frame duration being used
        if output_timestep_duration is not None:
            logging.info(
                f"Using frame duration: {output_timestep_duration:.4f} seconds "
                f"({output_timestep_duration * 1000:.2f} ms) per frame"
            )
        
        # Perform Viterbi decoding to get frame-level alignments
        viterbi_device = self.device
        alignments_batch = viterbi_decoding(
            log_probs_batch,
            y_batch,
            T_batch,
            U_batch,
            viterbi_device=viterbi_device,
        )
        
        # Add timestamps to utterance object
        utt_obj = add_t_start_end_to_utt_obj(
            utt_obj_batch[0], 
            alignments_batch[0], 
            output_timestep_duration
        )
        
        return {
            'utt_obj': utt_obj,
            'alignment': alignments_batch[0],
            'output_timestep_duration': output_timestep_duration,
            'num_frames': int(T_batch[0]),
        }
    
    def create_phoneme_alignments(
        self,
        utt_obj,
        alignment: List[int],
        output_timestep_duration: float,
        text: str
    ) -> List[Dict]:
        """
        Create frame-level phoneme alignments from token alignments.
        
        This method:
        1. Extracts token-level frame alignments from Viterbi decoding
        2. For each token, converts it to phonemes individually using G2P
        3. Distributes the token's frames to its phonemes proportionally
        4. Handles the case where multiple frames map to the same phoneme (correct CTC behavior)
        
        Returns: List of dictionaries with keys: frame_start, frame_end, time_start, time_end, phoneme, token, token_idx
        """
        # Get token sequence from utterance object
        token_sequence = []
        for segment in utt_obj.segments_and_tokens:
            if hasattr(segment, 'words_and_tokens'):
                for word_or_token in segment.words_and_tokens:
                    if hasattr(word_or_token, 'tokens'):
                        # It's a word, get its tokens
                        for token in word_or_token.tokens:
                            token_sequence.append(token.text)
                    else:
                        # It's a token
                        token_sequence.append(word_or_token.text)
            else:
                # It's a token
                token_sequence.append(segment.text)
        
        # Convert text to phonemes
        phonemes = self.text_to_phonemes(text)
        
        # Create a mapping from tokens to phonemes
        # This is simplified - we distribute phonemes across tokens based on character length
        phoneme_alignments = []
        
        # The alignment contains indices into token_ids_with_blanks
        # token_ids_with_blanks alternates: [blank, token1, blank, token2, ...]
        # So even indices (0, 2, 4...) are blanks, odd indices (1, 3, 5...) are tokens
        
        # Get token-level frame alignments
        token_frame_alignments = []
        prev_alignment = -1
        
        # Map alignment indices to token positions
        # alignment_idx -> token position: (alignment_idx - 1) // 2 if alignment_idx is odd
        for frame_idx, alignment_idx in enumerate(alignment):
            # Skip blank tokens (even indices)
            if alignment_idx % 2 == 1:
                # This is a real token at position (alignment_idx - 1) // 2
                token_pos = (alignment_idx - 1) // 2
                
                if token_pos < len(token_sequence):
                    if prev_alignment != alignment_idx:
                        # New token started
                        if prev_alignment >= 0 and token_frame_alignments:
                            # Close previous token
                            token_frame_alignments[-1]['end_frame'] = frame_idx - 1
                        
                        token_frame_alignments.append({
                            'token': token_sequence[token_pos],
                            'start_frame': frame_idx,
                            'end_frame': frame_idx,
                            'token_idx': token_pos,
                        })
                        prev_alignment = alignment_idx
                    else:
                        # Same token continues
                        if token_frame_alignments:
                            token_frame_alignments[-1]['end_frame'] = frame_idx
        
        # Close last token
        if token_frame_alignments:
            token_frame_alignments[-1]['end_frame'] = len(alignment) - 1
        
        # Now properly align phonemes to tokens based on text content
        # Key insight: Each token is converted to phonemes individually, then frames
        # within that token are distributed to its phonemes. This ensures:
        # 1. Phonemes are correctly aligned to tokens based on actual text content
        # 2. Multiple frames can map to the same phoneme (correct CTC behavior)
        # 3. Each phoneme gets appropriate frame span based on its token's frames
        phoneme_alignments = []
        
        for token_align in token_frame_alignments:
            token_text = token_align['token']
            
            # Skip blank tokens
            if token_text == '<b>' or token_text == '':
                continue
            
            # Clean token text (remove BPE markers)
            clean_token = token_text.replace('▁', '').replace(' ', '').strip()
            
            if not clean_token:
                continue
            
            # Convert this specific token to phonemes
            token_phonemes = self.text_to_phonemes(clean_token)
            
            if not token_phonemes:
                # Fallback: if no phonemes, skip this token
                continue
            
            # Get frame span for this token
            num_frames = token_align['end_frame'] - token_align['start_frame'] + 1
            num_phonemes = len(token_phonemes)
            
            # Distribute frames across phonemes for this token
            # Each phoneme gets at least 1 frame, distribute remaining frames proportionally
            if num_phonemes > 0:
                frames_per_phoneme = max(1, num_frames // num_phonemes)
                remaining_frames = num_frames - (frames_per_phoneme * num_phonemes)
                
                current_frame = token_align['start_frame']
                
                for i, phoneme in enumerate(token_phonemes):
                    # Calculate frames for this phoneme
                    phoneme_frames = frames_per_phoneme
                    # Distribute remaining frames to first few phonemes
                    if i < remaining_frames:
                        phoneme_frames += 1
                    
                    phoneme_start_frame = current_frame
                    phoneme_end_frame = current_frame + phoneme_frames - 1
                    
                    # Ensure we don't exceed token boundaries
                    phoneme_end_frame = min(phoneme_end_frame, token_align['end_frame'])
                    
                    time_start = phoneme_start_frame * output_timestep_duration
                    time_end = (phoneme_end_frame + 1) * output_timestep_duration
                    
                    phoneme_alignments.append({
                        'frame_start': int(phoneme_start_frame),
                        'frame_end': int(phoneme_end_frame),
                        'time_start': float(time_start),
                        'time_end': float(time_end),
                        'phoneme': phoneme,
                        'token': token_align['token'],
                        'token_idx': token_align['token_idx'],
                    })
                    
                    current_frame = phoneme_end_frame + 1
                    
                    # Safety check: don't exceed token boundaries
                    if current_frame > token_align['end_frame']:
                        break
        
        return phoneme_alignments
    
    def process_manifest(
        self,
        manifest_path: str,
        output_dir: str,
        batch_size: int = 1,
        frame_duration: float = None
    ):
        """Process all entries in a manifest file"""
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Read manifest
        logging.info(f"Reading manifest: {manifest_path}")
        with open(manifest_path, 'r') as f:
            manifest_lines = [json.loads(line) for line in f]
        
        logging.info(f"Processing {len(manifest_lines)} audio files...")
        
        all_alignments = []
        
        for idx, entry in enumerate(manifest_lines):
            if idx % 10 == 0:
                logging.info(f"Processing {idx + 1}/{len(manifest_lines)}...")
            
            audio_path = entry['audio_filepath']
            # Use normalized text if available, otherwise use raw text
            text = entry.get('normalized_text', entry.get('normalized_reference', entry.get('text', '')))
            
            if not text:
                logging.warning(f"Skipping {audio_path}: no text found")
                continue
            
            # Normalize the text before processing
            normalized_text = self.normalize_text(text)
            
            if not os.path.exists(audio_path):
                logging.warning(f"Skipping {audio_path}: file not found")
                continue
            
            try:
                # Get frame alignments (use normalized text for alignment)
                align_data = self.get_frame_alignments(audio_path, normalized_text, batch_size, frame_duration)
                
                # Create phoneme alignments
                phoneme_alignments = self.create_phoneme_alignments(
                    align_data['utt_obj'],
                    align_data['alignment'],
                    align_data['output_timestep_duration'],
                    normalized_text
                )
                
                # Save to file
                output_file = os.path.join(
                    output_dir,
                    f"{Path(audio_path).stem}_phoneme_alignments.json"
                )
                
                # Get phonemes from normalized text
                phonemes = self.text_to_phonemes(normalized_text)
                
                output_data = {
                    'audio_filepath': audio_path,
                    'text': text,  # Original text
                    'normalized_text': normalized_text,  # Normalized text used for alignment
                    'phonemes': phonemes,
                    'num_frames': align_data['num_frames'],
                    'frame_duration': align_data['output_timestep_duration'],
                    'alignments': phoneme_alignments,
                }
                
                with open(output_file, 'w') as f:
                    json.dump(output_data, f, indent=2)
                
                all_alignments.append({
                    'audio_filepath': audio_path,
                    'output_file': output_file,
                    'num_phonemes': len(phoneme_alignments),
                    'num_frames': align_data['num_frames'],
                })
                
            except Exception as e:
                logging.error(f"Error processing {audio_path}: {e}")
                continue
        
        # Save summary
        summary_file = os.path.join(output_dir, 'summary.json')
        with open(summary_file, 'w') as f:
            json.dump({
                'total_files': len(manifest_lines),
                'processed_files': len(all_alignments),
                'files': all_alignments,
            }, f, indent=2)
        
        logging.info(f"Processed {len(all_alignments)} files. Results saved to {output_dir}")
        logging.info(f"Summary saved to {summary_file}")


def main():
    parser = argparse.ArgumentParser(description='Generate frame-level phoneme alignments')
    
    parser.add_argument(
        '--model_path',
        type=str,
        default='stt_en_conformer_ctc_small.nemo',
        help='Path to the .nemo model file'
    )
    parser.add_argument(
        '--manifest',
        type=str,
        required=True,
        help='Path to manifest file (JSONL format)'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='./phoneme_alignments',
        help='Output directory for alignment files'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=1,
        help='Batch size for processing'
    )
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='Device to use (cuda/cpu). If not specified, auto-detect.'
    )
    parser.add_argument(
        '--frame_duration',
        type=float,
        default=None,
        help='Frame duration in seconds. If not specified, will be calculated from model config. '
             'For 25ms frames with 10ms overlap, use 0.04 (window_stride * subsampling_factor).'
    )
    
    args = parser.parse_args()
    
    # Validate paths
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model file not found: {args.model_path}")
    if not os.path.exists(args.manifest):
        raise FileNotFoundError(f"Manifest file not found: {args.manifest}")
    
    # Create aligner
    aligner = PhonemeAligner(args.model_path, device=args.device)
    
    # Process manifest
    aligner.process_manifest(args.manifest, args.output_dir, args.batch_size, args.frame_duration)


if __name__ == '__main__':
    main()

