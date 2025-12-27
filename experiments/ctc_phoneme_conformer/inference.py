#!/usr/bin/env python3
"""
Run inference with phoneme CTC model and extract frame-level phoneme predictions.

This script:
1. Loads a .nemo model
2. Processes audio files (single file or manifest)
3. Extracts predicted phoneme per frame (argmax, NO CTC merging)
4. Saves frame-level phoneme predictions to file

IMPORTANT: Temporal Subsampling
--------------------------------
The Conformer encoder applies temporal subsampling (typically 4x), so frame-level
predictions are at the encoder output frame rate (typically 40ms per frame), not
the preprocessor frame rate (10ms). The frame duration is automatically calculated
and included in the output.

Usage:
    # Single audio file
    python inference.py \
        --model_path model.nemo \
        --audio_file /path/to/audio.wav \
        --output_dir ./inference_output
    
    # Manifest file
    python inference.py \
        --model_path model.nemo \
        --manifest /path/to/manifest.json \
        --output_dir ./inference_output
"""

import argparse
import json
import os
import numpy as np
import torch
from pathlib import Path
from typing import List, Dict, Optional

from nemo.collections.asr.models import EncDecCTCModel
from nemo.utils import logging

from phoneme_processing import load_manifest


def get_encoder_frame_duration(model: EncDecCTCModel) -> float:
    """
    Get the actual frame duration at encoder/decoder output, accounting for temporal subsampling.
    
    For Conformer models:
    - Preprocessor frame shift: typically 10ms (window_stride)
    - Encoder subsampling: typically 4x (subsampling_factor)
    - Encoder output frame duration: preprocessor_frame_shift × subsampling_factor
    
    Args:
        model: NeMo EncDecCTCModel
    
    Returns:
        Frame duration in seconds at encoder/decoder output (typically 0.04 for 40ms frames)
    """
    # Get preprocessor frame shift (default: 10ms)
    preprocessor_frame_shift = 0.01
    if hasattr(model, 'preprocessor') and hasattr(model.preprocessor, 'cfg'):
        cfg = model.preprocessor.cfg
        if hasattr(cfg, 'window_stride'):
            preprocessor_frame_shift = cfg.window_stride
    
    # Get encoder subsampling factor (default: 4)
    subsampling_factor = 4
    if hasattr(model, 'encoder') and hasattr(model.encoder, 'cfg'):
        cfg = model.encoder.cfg
        if hasattr(cfg, 'subsampling_factor'):
            subsampling_factor = cfg.subsampling_factor
    
    # Calculate encoder output frame duration
    encoder_frame_duration = preprocessor_frame_shift * subsampling_factor
    return encoder_frame_duration


def load_audio(audio_path: str, sample_rate: int = 16000) -> torch.Tensor:
    """Load audio file and return as tensor."""
    try:
        import soundfile as sf
        audio, sr = sf.read(audio_path)
        if sr != sample_rate:
            logging.warning(f"Audio sample rate {sr} != {sample_rate}, resampling may be needed")
        # Convert to mono if stereo
        if len(audio.shape) > 1:
            audio = audio.mean(axis=1)
        return torch.tensor(audio, dtype=torch.float32)
    except ImportError:
        # Fallback to librosa
        try:
            import librosa
            audio, sr = librosa.load(audio_path, sr=sample_rate, mono=True)
            return torch.tensor(audio, dtype=torch.float32)
        except ImportError:
            raise ImportError("Please install soundfile or librosa: pip install soundfile librosa")


def get_frame_level_outputs(
    model: EncDecCTCModel,
    audio_signal: torch.Tensor,
    audio_length: Optional[torch.Tensor] = None,
    return_probs: bool = False
) -> Dict:
    """
    Get frame-level phoneme predictions from model (before CTC merging).
    
    IMPORTANT: Temporal Subsampling
    --------------------------------
    The Conformer encoder applies temporal subsampling (typically 4x), so the frame-level
    predictions are at the encoder output frame rate, not the preprocessor frame rate.
    
    - Preprocessor frame shift: typically 10ms (window_stride)
    - Encoder subsampling factor: typically 4x (subsampling_factor)
    - Encoder output frame duration: 10ms × 4 = 40ms per frame
    
    The returned frames are at the encoder/decoder output rate (40ms), not the preprocessor
    rate (10ms). Use get_encoder_frame_duration() to get the actual frame duration.
    
    Args:
        model: NeMo EncDecCTCModel
        audio_signal: Audio tensor [T] or [B, T]
        audio_length: Optional audio length tensor [B] or scalar
        return_probs: Whether to return probabilities (optional, for debugging)
    
    Returns:
        Dictionary with:
            - frame_predictions: Argmax token IDs per frame [B, T] (at encoder output rate)
            - frame_phonemes: Phoneme names per frame [B, T] (list of strings, at encoder output rate)
            - probs: Probabilities [B, T, V] (if return_probs=True, at encoder output rate)
            - audio_length: Actual audio length after preprocessing and encoder subsampling
            - frame_duration: Frame duration in seconds at encoder output (typically 0.04s)
    """
    model.eval()
    
    # Ensure batch dimension
    if audio_signal.dim() == 1:
        audio_signal = audio_signal.unsqueeze(0)  # [1, T]
    
    batch_size = audio_signal.shape[0]
    
    # Set audio_length if not provided
    if audio_length is None:
        audio_length = torch.tensor([audio_signal.shape[1]] * batch_size, dtype=torch.long)
    elif isinstance(audio_length, (int, float)):
        audio_length = torch.tensor([int(audio_length)] * batch_size, dtype=torch.long)
    elif audio_length.dim() == 0:
        audio_length = audio_length.unsqueeze(0)
    
    # Move to device
    device = next(model.parameters()).device
    audio_signal = audio_signal.to(device)
    audio_length = audio_length.to(device)
    
    with torch.no_grad():
        # Preprocess audio
        processed_signal, processed_length = model.preprocessor(
            input_signal=audio_signal,
            length=audio_length
        )
        
        # Forward pass through encoder
        encoded, encoded_len = model.encoder(
            audio_signal=processed_signal,
            length=processed_length
        )
        
        # Get log probabilities from decoder
        log_probs = model.decoder(encoder_output=encoded)  # [B, T, V]
        
        # Get probabilities (optional, for debugging)
        probs = None
        if return_probs:
            probs = torch.exp(log_probs)  # [B, T, V]
        
        # Get frame-level predictions (argmax per frame) - NO CTC MERGING
        frame_predictions = log_probs.argmax(dim=-1)  # [B, T] - token IDs per frame
        
        # Get vocabulary size (decoder includes blank token)
        decoder_vocab_size = log_probs.shape[-1]  # Actual vocab size from decoder (includes blank)
        
        # Convert token IDs to phoneme names
        frame_phonemes = []
        if hasattr(model, 'tokenizer') and model.tokenizer is not None:
            tokenizer = model.tokenizer
            tokenizer_vocab_size = tokenizer.vocab_size  # Tokenizer vocab size (without blank)
            blank_id = decoder_vocab_size - 1  # Blank is last token in decoder
            
            for b in range(batch_size):
                frame_phonemes_batch = []
                for t in range(frame_predictions.shape[1]):
                    token_id = frame_predictions[b, t].item()
                    
                    # Handle blank token (added by CTC decoder)
                    if token_id == blank_id:
                        phoneme = '<blank>'
                    # Handle token IDs within tokenizer vocabulary
                    elif token_id < tokenizer_vocab_size:
                        phoneme = tokenizer.inv_vocab.get(token_id, '<unk>')
                    # Handle out-of-range token IDs
                    else:
                        phoneme = '<unk>'
                    
                    frame_phonemes_batch.append(phoneme)
                frame_phonemes.append(frame_phonemes_batch)
        elif hasattr(model.decoder, 'vocabulary'):
            vocab = model.decoder.vocabulary
            vocab_size = len(vocab)
            blank_id = decoder_vocab_size - 1  # Blank is last token
            
            for b in range(batch_size):
                frame_phonemes_batch = []
                for t in range(frame_predictions.shape[1]):
                    token_id = frame_predictions[b, t].item()
                    
                    # Handle blank token
                    if token_id == blank_id:
                        phoneme = '<blank>'
                    # Handle token IDs within vocabulary
                    elif token_id < vocab_size:
                        phoneme = vocab[token_id]
                    else:
                        phoneme = '<unk>'
                    
                    frame_phonemes_batch.append(phoneme)
                frame_phonemes.append(frame_phonemes_batch)
        else:
            # Fallback: check if token ID is blank (last token)
            blank_id = decoder_vocab_size - 1
            for b in range(batch_size):
                frame_phonemes_batch = []
                for t in range(frame_predictions.shape[1]):
                    token_id = frame_predictions[b, t].item()
                    if token_id == blank_id:
                        phoneme = '<blank>'
                    else:
                        phoneme = f"ID_{token_id}"
                frame_phonemes.append(frame_phonemes_batch)
        
        # Move to CPU
        frame_predictions = frame_predictions.cpu()
        encoded_len = encoded_len.cpu()
        if probs is not None:
            probs = probs.cpu()
    
    # Calculate actual frame duration accounting for encoder subsampling
    frame_duration = get_encoder_frame_duration(model)
    
    result = {
        'frame_predictions': frame_predictions.numpy(),  # [B, T] - token IDs (at encoder output rate)
        'frame_phonemes': frame_phonemes,  # [B, T] - list of phoneme names per frame (at encoder output rate)
        'audio_length': encoded_len.numpy() if encoded_len is not None else None,  # Length after encoder subsampling
        'frame_duration': frame_duration,  # Frame duration in seconds at encoder output (typically 0.04s for 40ms frames)
    }
    
    if probs is not None:
        result['probs'] = probs.numpy()
    
    return result


def process_single_audio(
    model: EncDecCTCModel,
    audio_path: str,
    output_dir: str,
    save_numpy: bool = True,
    save_json: bool = True,
    save_txt: bool = True,
    sample_rate: int = 16000
) -> Dict:
    """Process a single audio file and save frame-level phoneme predictions (without CTC merging)."""
    logging.info(f"Processing audio: {audio_path}")
    
    # Load audio
    audio_signal = load_audio(audio_path, sample_rate=sample_rate)
    audio_length = torch.tensor([len(audio_signal)], dtype=torch.long)
    
    # Get frame-level outputs (phonemes per frame, no CTC merging)
    outputs = get_frame_level_outputs(
        model,
        audio_signal,
        audio_length,
        return_probs=False  # Don't need probabilities, just phonemes
    )
    
    # Extract frame phonemes (first batch)
    frame_phonemes = outputs['frame_phonemes'][0]  # List of phoneme names per frame (at encoder output rate)
    frame_predictions = outputs['frame_predictions'][0]  # [T] token IDs (at encoder output rate)
    num_frames = len(frame_phonemes)
    frame_duration = outputs.get('frame_duration', 0.04)  # Frame duration in seconds (typically 0.04s for 40ms)
    
    # Prepare output data
    audio_basename = Path(audio_path).stem
    result = {
        'audio_path': audio_path,
        'num_frames': num_frames,
        'frame_duration': frame_duration,  # Frame duration in seconds (accounts for encoder subsampling)
        'frame_phonemes': frame_phonemes,  # List of phoneme names per frame (at encoder output rate)
        'frame_predictions': frame_predictions.tolist(),  # Token IDs per frame (at encoder output rate)
    }
    
    # Save outputs
    os.makedirs(output_dir, exist_ok=True)
    
    if save_numpy:
        # Save as numpy files
        npz_path = os.path.join(output_dir, f"{audio_basename}_frame_phonemes.npz")
        np.savez_compressed(
            npz_path,
            frame_predictions=frame_predictions,  # [T] token IDs
            audio_length=outputs['audio_length'][0] if outputs['audio_length'] is not None else None,
        )
        result['numpy_file'] = npz_path
        logging.info(f"Saved numpy outputs to: {npz_path}")
    
    if save_json:
        # Save as JSON
        json_path = os.path.join(output_dir, f"{audio_basename}_frame_phonemes.json")
        with open(json_path, 'w') as f:
            json.dump(result, f, indent=2)
        result['json_file'] = json_path
        logging.info(f"Saved JSON outputs to: {json_path}")
    
    if save_txt:
        # Save as text file (one phoneme per line)
        txt_path = os.path.join(output_dir, f"{audio_basename}_frame_phonemes.txt")
        with open(txt_path, 'w') as f:
            f.write(f"# Frame-level phoneme predictions for: {audio_path}\n")
            f.write(f"# Total frames: {num_frames}\n")
            f.write("# Format: frame_index phoneme\n")
            for frame_idx, phoneme in enumerate(frame_phonemes):
                f.write(f"{frame_idx}\t{phoneme}\n")
        result['txt_file'] = txt_path
        logging.info(f"Saved text outputs to: {txt_path}")
    
    # Log sample of frame phonemes
    sample_size = min(20, num_frames)
    sample_phonemes = ' '.join(frame_phonemes[:sample_size])
    logging.info(f"Frame duration: {frame_duration*1000:.1f}ms (accounts for encoder subsampling)")
    logging.info(f"Frame phonemes (first {sample_size} frames): {sample_phonemes}")
    if num_frames > sample_size:
        logging.info(f"... ({num_frames - sample_size} more frames)")
    
    # Diagnostic: Count token types
    unique_phonemes = {}
    for phoneme in frame_phonemes:
        unique_phonemes[phoneme] = unique_phonemes.get(phoneme, 0) + 1
    
    # Count problematic tokens
    unk_count = unique_phonemes.get('<unk>', 0)
    blank_count = unique_phonemes.get('<blank>', 0)
    total_frames = num_frames
    
    logging.info(f"Token statistics:")
    logging.info(f"  Total frames: {total_frames}")
    logging.info(f"  <blank> tokens: {blank_count} ({100*blank_count/total_frames:.1f}%)")
    logging.info(f"  <unk> tokens: {unk_count} ({100*unk_count/total_frames:.1f}%)")
    logging.info(f"  Unique phonemes: {len([p for p in unique_phonemes.keys() if p not in ['<unk>', '<blank>', '<pad>', '<bos>', '<eos>']])}")
    
    if unk_count > total_frames * 0.1:  # More than 10% unk tokens
        logging.warning(f"High number of <unk> tokens detected! This may indicate a vocabulary mismatch.")
        # Log some example token IDs that are causing <unk>
        unk_token_ids = []
        frame_pred_array = frame_predictions if isinstance(frame_predictions, np.ndarray) else np.array(frame_predictions)
        for idx, (frame_id, phoneme) in enumerate(zip(frame_pred_array, frame_phonemes)):
            if phoneme == '<unk>':
                unk_token_ids.append((idx, int(frame_id)))
                if len(unk_token_ids) >= 10:
                    break
        if unk_token_ids:
            logging.warning(f"Example <unk> token IDs: {unk_token_ids[:10]}")
    
    return result


def process_manifest(
    model: EncDecCTCModel,
    manifest_path: str,
    output_dir: str,
    save_numpy: bool = True,
    save_json: bool = True,
    save_txt: bool = True,
    max_samples: Optional[int] = None,
    sample_rate: int = 16000
) -> List[Dict]:
    """Process multiple audio files from manifest."""
    entries = load_manifest(manifest_path)
    
    if max_samples:
        entries = entries[:max_samples]
    
    logging.info(f"Processing {len(entries)} audio files from manifest...")
    
    results = []
    for idx, entry in enumerate(entries):
        audio_path = entry.get('audio_filepath', '')
        if not audio_path or not os.path.exists(audio_path):
            logging.warning(f"Skipping entry {idx}: audio file not found: {audio_path}")
            continue
        
        try:
            result = process_single_audio(
                model,
                audio_path,
                output_dir,
                save_numpy=save_numpy,
                save_json=save_json,
                save_txt=save_txt,
                sample_rate=sample_rate
            )
            result['reference_text'] = entry.get('text', '')
            results.append(result)
        except Exception as e:
            logging.error(f"Error processing {audio_path}: {e}")
            continue
        
        if (idx + 1) % 10 == 0:
            logging.info(f"Processed {idx + 1}/{len(entries)} files...")
    
    # Save summary
    summary_path = os.path.join(output_dir, 'inference_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(results, f, indent=2)
    logging.info(f"Saved inference summary to: {summary_path}")
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description='Run inference with phoneme CTC model and extract frame-level phoneme predictions (no CTC merging)'
    )
    parser.add_argument(
        '--model_path',
        type=str,
        required=True,
        help='Path to .nemo model file'
    )
    parser.add_argument(
        '--audio_file',
        type=str,
        default=None,
        help='Path to single audio file (WAV format)'
    )
    parser.add_argument(
        '--manifest',
        type=str,
        default=None,
        help='Path to manifest file (JSONL format)'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='./inference_output',
        help='Output directory for frame-level outputs'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
        help='Device to use (cuda or cpu)'
    )
    parser.add_argument(
        '--sample_rate',
        type=int,
        default=16000,
        help='Audio sample rate (default: 16000)'
    )
    parser.add_argument(
        '--max_samples',
        type=int,
        default=None,
        help='Maximum number of samples to process from manifest (for testing)'
    )
    parser.add_argument(
        '--save_numpy',
        action='store_true',
        default=True,
        help='Save frame-level outputs as numpy files'
    )
    parser.add_argument(
        '--save_json',
        action='store_true',
        default=True,
        help='Save frame-level outputs as JSON files'
    )
    parser.add_argument(
        '--save_txt',
        action='store_true',
        default=True,
        help='Save frame-level phonemes as text files (one phoneme per line)'
    )
    
    args = parser.parse_args()
    
    # Validate inputs
    if not args.audio_file and not args.manifest:
        raise ValueError("Must provide either --audio_file or --manifest")
    if args.audio_file and args.manifest:
        raise ValueError("Provide either --audio_file or --manifest, not both")
    
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model file not found: {args.model_path}")
    
    logging.info("=" * 60)
    logging.info("Loading model...")
    logging.info(f"Model: {args.model_path}")
    logging.info(f"Device: {args.device}")
    logging.info("=" * 60)
    
    # Load model
    model = EncDecCTCModel.restore_from(restore_path=args.model_path, map_location=args.device)
    model = model.to(args.device)
    model.eval()
    
    # Log vocabulary information
    if hasattr(model, 'tokenizer') and model.tokenizer is not None:
        tokenizer_vocab_size = model.tokenizer.vocab_size
        logging.info(f"Tokenizer vocabulary size: {tokenizer_vocab_size}")
    else:
        tokenizer_vocab_size = None
    
    decoder_vocab_size = model.decoder.num_classes if hasattr(model.decoder, 'num_classes') else None
    if decoder_vocab_size:
        logging.info(f"Decoder vocabulary size (includes blank): {decoder_vocab_size}")
        if tokenizer_vocab_size:
            logging.info(f"Blank token ID: {decoder_vocab_size - 1}")
    
    if hasattr(model.decoder, 'vocabulary'):
        logging.info(f"Decoder vocabulary length: {len(model.decoder.vocabulary)}")
    
    # Process audio
    if args.audio_file:
        if not os.path.exists(args.audio_file):
            raise FileNotFoundError(f"Audio file not found: {args.audio_file}")
        
        result = process_single_audio(
            model,
            args.audio_file,
            args.output_dir,
            save_numpy=args.save_numpy,
            save_json=args.save_json,
            save_txt=args.save_txt,
            sample_rate=args.sample_rate
        )
        
        logging.info("=" * 60)
        logging.info("Inference complete!")
        logging.info(f"Number of frames: {result['num_frames']}")
        logging.info(f"Frame phonemes saved to: {result.get('txt_file', 'N/A')}")
        logging.info("=" * 60)
        
    elif args.manifest:
        if not os.path.exists(args.manifest):
            raise FileNotFoundError(f"Manifest file not found: {args.manifest}")
        
        results = process_manifest(
            model,
            args.manifest,
            args.output_dir,
            save_numpy=args.save_numpy,
            save_json=args.save_json,
            save_txt=args.save_txt,
            max_samples=args.max_samples,
            sample_rate=args.sample_rate
        )
        
        logging.info("=" * 60)
        logging.info("Inference complete!")
        logging.info(f"Processed {len(results)} audio files")
        logging.info(f"Outputs saved to: {args.output_dir}")
        logging.info("=" * 60)


if __name__ == '__main__':
    main()

