#!/usr/bin/env python3
"""
Generate timestamp-wise phoneme labels for audio files in a manifest.

This script:
1. Loads a .nemo model
2. Processes all audio files in a manifest
3. Generates frame-level phoneme predictions
4. Converts frames to timestamps
5. Outputs timestamped phoneme labels

IMPORTANT: Temporal Subsampling
--------------------------------
The Conformer encoder applies temporal subsampling (typically 4x), so frame-level
predictions are at the encoder output frame rate (typically 40ms per frame), not
the preprocessor frame rate (10ms). The frame duration is automatically calculated
to account for this subsampling.

Usage:
    python labeling_phone.py \
        --model_path model.nemo \
        --manifest /path/to/manifest.json \
        --output_dir ./phoneme_labels \
        --output_format json
"""

import argparse
import json
import os
import torch
from pathlib import Path
from typing import List, Dict, Optional

from nemo.collections.asr.models import EncDecCTCModel
from nemo.utils import logging

from phoneme_processing import load_manifest
from inference import get_frame_level_outputs, load_audio, get_encoder_frame_duration


def get_frame_duration(model: EncDecCTCModel) -> float:
    """
    Get frame duration in seconds at encoder/decoder output, accounting for temporal subsampling.
    
    IMPORTANT: This returns the frame duration at the encoder output (typically 40ms),
    not the preprocessor frame shift (10ms). The Conformer encoder applies 4x temporal
    subsampling, so encoder output frames are 4x longer than preprocessor frames.
    
    Returns:
        Frame duration in seconds at encoder output (typically 0.04 for 40ms frames)
    """
    return get_encoder_frame_duration(model)


def convert_frames_to_timestamps(
    frame_phonemes: List[str],
    frame_duration: float,
    start_time: float = 0.0
) -> List[Dict]:
    """
    Convert frame-level phonemes to timestamped labels.
    
    Args:
        frame_phonemes: List of phoneme names per frame
        frame_duration: Duration of each frame in seconds
        start_time: Start time offset (default: 0.0)
    
    Returns:
        List of dictionaries with 'start', 'end', 'phoneme' keys
    """
    if not frame_phonemes:
        return []
    
    timestamps = []
    current_phoneme = None
    current_start = start_time
    
    for frame_idx, phoneme in enumerate(frame_phonemes):
        # Skip blank tokens for labeling (they don't represent actual phonemes)
        if phoneme in ['<blank>', '<pad>', '<unk>', '<bos>', '<eos>']:
            # If we were tracking a phoneme, end it before the blank
            if current_phoneme is not None:
                end_time = start_time + frame_idx * frame_duration
                timestamps.append({
                    'start': current_start,
                    'end': end_time,
                    'phoneme': current_phoneme
                })
                current_phoneme = None
            continue
        
        # If phoneme changed, save previous phoneme and start new one
        if phoneme != current_phoneme:
            # End previous phoneme if exists
            if current_phoneme is not None:
                end_time = start_time + frame_idx * frame_duration
                timestamps.append({
                    'start': current_start,
                    'end': end_time,
                    'phoneme': current_phoneme
                })
            
            # Start new phoneme
            current_phoneme = phoneme
            current_start = start_time + frame_idx * frame_duration
    
    # Don't forget the last phoneme
    if current_phoneme is not None:
        end_time = start_time + len(frame_phonemes) * frame_duration
        timestamps.append({
            'start': current_start,
            'end': end_time,
            'phoneme': current_phoneme
        })
    
    return timestamps


def process_audio_for_labeling(
    model: EncDecCTCModel,
    audio_path: str,
    frame_duration: Optional[float] = None,
    sample_rate: int = 16000
) -> Dict:
    """
    Process a single audio file and generate timestamped phoneme labels.
    
    Args:
        model: NeMo EncDecCTCModel
        audio_path: Path to audio file
        frame_duration: Frame duration in seconds (if None, auto-detect from model outputs)
        sample_rate: Audio sample rate
    
    Returns:
        Dictionary with timestamped labels and metadata
    """
    # Load audio
    audio_signal = load_audio(audio_path, sample_rate=sample_rate)
    audio_length = torch.tensor([len(audio_signal)], dtype=torch.long)
    
    # Get frame-level outputs
    outputs = get_frame_level_outputs(
        model,
        audio_signal,
        audio_length,
        return_probs=False
    )
    
    # Extract frame phonemes (first batch)
    frame_phonemes = outputs['frame_phonemes'][0]  # List of phoneme names per frame (at encoder output rate)
    
    # Use frame_duration from outputs if available (accounts for subsampling), otherwise use provided value
    if frame_duration is None:
        frame_duration = outputs.get('frame_duration', get_encoder_frame_duration(model))
    
    # Convert to timestamps
    timestamps = convert_frames_to_timestamps(
        frame_phonemes,
        frame_duration,
        start_time=0.0
    )
    
    # Calculate total duration
    total_duration = len(frame_phonemes) * frame_duration
    
    return {
        'audio_path': audio_path,
        'total_duration': total_duration,
        'num_frames': len(frame_phonemes),
        'frame_duration': frame_duration,
        'phoneme_labels': timestamps,
        'frame_phonemes': frame_phonemes  # Keep raw frame predictions too
    }


def save_labels_json(labels: Dict, output_path: str):
    """Save labels in JSON format."""
    with open(output_path, 'w') as f:
        json.dump(labels, f, indent=2)


def save_labels_textgrid(labels: Dict, output_path: str):
    """
    Save labels in TextGrid format (Praat-compatible).
    
    Note: This creates a simple TextGrid format. For full Praat compatibility,
    you may need additional formatting.
    """
    phoneme_labels = labels['phoneme_labels']
    
    with open(output_path, 'w') as f:
        f.write('File type = "ooTextFile"\n')
        f.write('Object class = "TextGrid"\n\n')
        f.write(f'xmin = 0\n')
        f.write(f'xmax = {labels["total_duration"]:.6f}\n')
        f.write('tiers? <exists>\n')
        f.write('size = 1\n')
        f.write('item []:\n')
        f.write('    item [1]:\n')
        f.write('        class = "IntervalTier"\n')
        f.write('        name = "phonemes"\n')
        f.write(f'        xmin = 0\n')
        f.write(f'        xmax = {labels["total_duration"]:.6f}\n')
        f.write(f'        intervals: size = {len(phoneme_labels)}\n')
        
        for idx, label in enumerate(phoneme_labels):
            f.write(f'        intervals [{idx + 1}]:\n')
            f.write(f'            xmin = {label["start"]:.6f}\n')
            f.write(f'            xmax = {label["end"]:.6f}\n')
            f.write(f'            text = "{label["phoneme"]}"\n')


def save_labels_csv(labels: Dict, output_path: str):
    """Save labels in CSV format."""
    import csv
    
    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['start', 'end', 'phoneme', 'duration'])
        
        for label in labels['phoneme_labels']:
            duration = label['end'] - label['start']
            writer.writerow([
                f"{label['start']:.6f}",
                f"{label['end']:.6f}",
                label['phoneme'],
                f"{duration:.6f}"
            ])


def process_manifest(
    model: EncDecCTCModel,
    manifest_path: str,
    output_dir: str,
    output_format: str = 'json',
    frame_duration: Optional[float] = None,
    sample_rate: int = 16000,
    max_samples: Optional[int] = None
) -> List[Dict]:
    """
    Process all audio files in manifest and generate timestamped labels.
    
    Args:
        model: NeMo EncDecCTCModel
        manifest_path: Path to manifest file
        output_dir: Output directory for labels
        output_format: Output format ('json', 'textgrid', 'csv', or 'all')
        frame_duration: Frame duration in seconds (if None, auto-detect from model, accounts for encoder subsampling)
        sample_rate: Audio sample rate
        max_samples: Maximum number of samples to process (for testing)
    
    Returns:
        List of label dictionaries
    """
    entries = load_manifest(manifest_path)
    
    if max_samples:
        entries = entries[:max_samples]
    
    logging.info(f"Processing {len(entries)} audio files from manifest...")
    logging.info(f"Output format: {output_format}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    all_labels = []
    
    for idx, entry in enumerate(entries):
        audio_path = entry.get('audio_filepath', '')
        if not audio_path or not os.path.exists(audio_path):
            logging.warning(f"Skipping entry {idx}: audio file not found: {audio_path}")
            continue
        
        try:
            logging.info(f"Processing [{idx+1}/{len(entries)}]: {Path(audio_path).name}")
            
            # Generate labels
            labels = process_audio_for_labeling(
                model,
                audio_path,
                frame_duration,
                sample_rate=sample_rate
            )
            
            # Add reference text if available
            labels['reference_text'] = entry.get('text', '')
            
            # Save labels
            audio_basename = Path(audio_path).stem
            
            if output_format in ['json', 'all']:
                json_path = os.path.join(output_dir, f"{audio_basename}_phoneme_labels.json")
                save_labels_json(labels, json_path)
                labels['json_file'] = json_path
            
            if output_format in ['textgrid', 'all']:
                textgrid_path = os.path.join(output_dir, f"{audio_basename}_phoneme_labels.TextGrid")
                save_labels_textgrid(labels, textgrid_path)
                labels['textgrid_file'] = textgrid_path
            
            if output_format in ['csv', 'all']:
                csv_path = os.path.join(output_dir, f"{audio_basename}_phoneme_labels.csv")
                save_labels_csv(labels, csv_path)
                labels['csv_file'] = csv_path
            
            all_labels.append(labels)
            
            # Log summary
            num_phonemes = len(labels['phoneme_labels'])
            logging.info(f"  Generated {num_phonemes} phoneme segments, duration: {labels['total_duration']:.2f}s")
            
        except Exception as e:
            logging.error(f"Error processing {audio_path}: {e}")
            import traceback
            logging.error(traceback.format_exc())
            continue
        
        if (idx + 1) % 10 == 0:
            logging.info(f"Processed {idx + 1}/{len(entries)} files...")
    
    # Save summary
    summary_path = os.path.join(output_dir, 'labeling_summary.json')
    summary = {
        'total_files': len(all_labels),
        'manifest_path': manifest_path,
        'frame_duration': frame_duration,
        'output_format': output_format,
        'labels': all_labels
    }
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    logging.info(f"Saved labeling summary to: {summary_path}")
    
    return all_labels


def main():
    parser = argparse.ArgumentParser(
        description='Generate timestamp-wise phoneme labels for audio files in manifest'
    )
    parser.add_argument(
        '--model_path',
        type=str,
        required=True,
        help='Path to .nemo model file'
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
        default='./phoneme_labels',
        help='Output directory for phoneme labels'
    )
    parser.add_argument(
        '--output_format',
        type=str,
        default='json',
        choices=['json', 'textgrid', 'csv', 'all'],
        help='Output format: json, textgrid, csv, or all'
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
        '--frame_duration',
        type=float,
        default=None,
        help='Frame duration in seconds at encoder output (default: auto-detect from model, accounts for 4x subsampling)'
    )
    parser.add_argument(
        '--max_samples',
        type=int,
        default=None,
        help='Maximum number of samples to process (for testing)'
    )
    
    args = parser.parse_args()
    
    # Validate inputs
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model file not found: {args.model_path}")
    if not os.path.exists(args.manifest):
        raise FileNotFoundError(f"Manifest file not found: {args.manifest}")
    
    logging.info("=" * 60)
    logging.info("Phoneme Labeling Script")
    logging.info("=" * 60)
    logging.info(f"Model: {args.model_path}")
    logging.info(f"Manifest: {args.manifest}")
    logging.info(f"Output directory: {args.output_dir}")
    logging.info(f"Output format: {args.output_format}")
    logging.info(f"Device: {args.device}")
    logging.info("=" * 60)
    
    # Load model
    logging.info("Loading model...")
    model = EncDecCTCModel.restore_from(restore_path=args.model_path, map_location=args.device)
    model = model.to(args.device)
    model.eval()
    logging.info("Model loaded successfully")
    
    # Get frame duration
    if args.frame_duration is None:
        frame_duration = get_frame_duration(model)
        logging.info(f"Auto-detected frame duration: {frame_duration:.4f}s ({frame_duration*1000:.1f}ms)")
    else:
        frame_duration = args.frame_duration
        logging.info(f"Using frame duration: {frame_duration:.4f}s ({frame_duration*1000:.1f}ms)")
    
    # Process manifest
    logging.info("Starting labeling process...")
    all_labels = process_manifest(
        model,
        args.manifest,
        args.output_dir,
        output_format=args.output_format,
        frame_duration=frame_duration,
        sample_rate=args.sample_rate,
        max_samples=args.max_samples
    )
    
    logging.info("=" * 60)
    logging.info("Labeling complete!")
    logging.info(f"Processed {len(all_labels)} audio files")
    logging.info(f"Labels saved to: {args.output_dir}")
    logging.info("=" * 60)


if __name__ == '__main__':
    main()

