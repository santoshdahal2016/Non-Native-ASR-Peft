"""
Generate frame-level phonetic labels for LibriSpeech using Montreal Forced Aligner (MFA).

This script processes a LibriSpeech manifest file and generates frame-level phonetic
alignments using MFA with the english_mfa model and english_us_arpa dictionary.

Frame Duration Explanation:
--------------------------
The frame_duration parameter determines the temporal resolution of the output labels.

For Conformer models:
- Window size: 25ms (the analysis window used for feature extraction)
- Hop size: 10ms (the step between consecutive frames = preprocessor frame shift)
- Encoder subsampling: 4x (the encoder reduces temporal resolution by 4x)
- Encoder output frame rate: 10ms × 4 = 40ms

Recommended settings:
- frame_duration = 0.01 (10ms): Matches preprocessor frame rate
  Use this for fine-grained alignments or when working with preprocessor features
  
- frame_duration = 0.04 (40ms): Matches encoder output frame rate
  Use this when aligning with encoder outputs or embeddings

Example usage:
    # For preprocessor frames (10ms):
    python librespeech_phoneme.py --manifest ... --output_dir ... --frame_duration 0.01
    
    # For encoder frames (40ms):
    python librespeech_phoneme.py --manifest ... --output_dir ... --frame_duration 0.04
"""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

try:
    import textgrid
    TEXTGRID_AVAILABLE = True
    TEXTGRID_ALT = False
except ImportError:
    try:
        from textgrids import TextGrid as TextGridAlt
        TEXTGRID_AVAILABLE = True
        TEXTGRID_ALT = True
    except ImportError:
        TEXTGRID_AVAILABLE = False
        TEXTGRID_ALT = False
        TextGridAlt = None

from tqdm import tqdm


# Conformer frame rate constants
CONFORMER_PREPROCESSOR_FRAME_SHIFT = 0.01  # 10ms (hop size)
CONFORMER_WINDOW_SIZE = 0.025  # 25ms (window size)
CONFORMER_ENCODER_SUBSAMPLING = 4  # 4x subsampling
CONFORMER_ENCODER_FRAME_RATE = CONFORMER_PREPROCESSOR_FRAME_SHIFT * CONFORMER_ENCODER_SUBSAMPLING  # 40ms


def get_conformer_frame_duration(target: str = "preprocessor") -> float:
    """
    Get the appropriate frame duration for Conformer models.
    
    Args:
        target: "preprocessor" (10ms) or "encoder" (40ms)
    
    Returns:
        Frame duration in seconds
    
    Examples:
        >>> get_conformer_frame_duration("preprocessor")  # 0.01 (10ms)
        >>> get_conformer_frame_duration("encoder")       # 0.04 (40ms)
    """
    if target.lower() == "preprocessor":
        return CONFORMER_PREPROCESSOR_FRAME_SHIFT
    elif target.lower() == "encoder":
        return CONFORMER_ENCODER_FRAME_RATE
    else:
        raise ValueError(f"target must be 'preprocessor' or 'encoder', got '{target}'")


def load_manifest(manifest_path: str) -> List[Dict]:
    """Load manifest file (JSONL format)."""
    entries = []
    with open(manifest_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def prepare_mfa_corpus(
    manifest_entries: List[Dict],
    corpus_dir: str,
    audio_dir: str
) -> str:
    """
    Prepare corpus directory for MFA alignment.
    
    MFA expects:
    - corpus_dir/
      - speaker_id/
        - audio_file.wav
        - audio_file.txt (transcription)
    
    Returns path to corpus directory.
    """
    os.makedirs(corpus_dir, exist_ok=True)
    os.makedirs(audio_dir, exist_ok=True)
    
    # Group by speaker (extract from audio path)
    speaker_dict = {}
    
    for idx, entry in enumerate(manifest_entries):
        audio_path = entry['audio_filepath']
        text = entry['text']
        
        # Extract speaker ID from path (e.g., /path/to/8230/279154/file.flac -> 8230)
        # LibriSpeech structure: .../speaker_id/chapter_id/file.flac
        path_parts = Path(audio_path).parts
        speaker_id = None
        for part in path_parts:
            # LibriSpeech speaker IDs are typically 4-digit numbers
            if part.isdigit() and len(part) == 4:
                speaker_id = part
                break
        
        if speaker_id is None:
            # Fallback: use a default speaker ID
            speaker_id = "default"
        
        if speaker_id not in speaker_dict:
            speaker_dict[speaker_id] = []
        
        # Get base filename without extension
        audio_filename = Path(audio_path).stem
        speaker_dict[speaker_id].append({
            'audio_path': audio_path,
            'text': text,
            'filename': audio_filename
        })
    
    # Create corpus structure
    for speaker_id, files in speaker_dict.items():
        speaker_dir = os.path.join(corpus_dir, speaker_id)
        os.makedirs(speaker_dir, exist_ok=True)
        
        for file_info in files:
            # Create symlink or copy audio file
            source_path = file_info['audio_path']
            target_audio = os.path.join(speaker_dir, f"{file_info['filename']}.wav")
            
            # Remove target if it exists (from previous failed attempt)
            if os.path.exists(target_audio):
                try:
                    os.remove(target_audio)
                except OSError:
                    pass  # Ignore if removal fails
            
            # Check if source file exists
            if not os.path.exists(source_path):
                print(f"Warning: Source audio file not found: {source_path}")
                continue
            
            # Handle audio file conversion/copying
            if source_path.endswith('.wav'):
                # For WAV files, create symlink
                try:
                    os.symlink(source_path, target_audio)
                except OSError as e:
                    # If symlink fails (e.g., cross-filesystem), try copying
                    import shutil
                    shutil.copy2(source_path, target_audio)
            else:
                # For non-WAV files (FLAC, etc.), convert to WAV
                conversion_success = False
                
                # Try ffmpeg first
                try:
                    result = subprocess.run(
                        ['ffmpeg', '-i', source_path, '-ar', '16000', '-ac', '1', '-y', target_audio],
                        check=True,
                        capture_output=True,
                        text=True
                    )
                    conversion_success = True
                except (subprocess.CalledProcessError, FileNotFoundError) as e:
                    # Try using soundfile if available
                    try:
                        import soundfile as sf
                        audio_data, sample_rate = sf.read(source_path)
                        # Resample to 16kHz if needed
                        if sample_rate != 16000:
                            try:
                                import librosa
                                audio_data = librosa.resample(audio_data, orig_sr=sample_rate, target_sr=16000)
                                sample_rate = 16000
                            except ImportError:
                                print(f"Warning: librosa not available for resampling. Using original sample rate {sample_rate}")
                        # Convert to mono if needed
                        if len(audio_data.shape) > 1:
                            audio_data = audio_data.mean(axis=1)
                        sf.write(target_audio, audio_data, sample_rate)
                        conversion_success = True
                    except (ImportError, Exception) as e2:
                        # Last resort: try symlink (MFA might handle it with ffmpeg)
                        print(f"Warning: Could not convert {source_path} to WAV. Trying symlink...")
                        try:
                            os.symlink(source_path, target_audio)
                            conversion_success = True
                        except OSError:
                            print(f"Error: Failed to process audio file {source_path}: {e}, {e2}")
                            continue
                
                if not conversion_success:
                    print(f"Warning: Failed to process {source_path}, skipping...")
                    continue
            
            # Create text file with transcription
            text_file = os.path.join(speaker_dir, f"{file_info['filename']}.txt")
            with open(text_file, 'w') as f:
                f.write(file_info['text'])
    
    return corpus_dir


def run_mfa_alignment(
    corpus_dir: str,
    output_dir: str,
    model_name: str = "english_mfa",
    dictionary_name: str = "english_us_arpa",
    num_jobs: int = 4
) -> str:
    """
    Run MFA alignment on the prepared corpus.
    
    Returns path to output directory containing TextGrid files.
    
    Note: MFA pretrained models need to be downloaded first using:
        mfa model download acoustic english_mfa
        mfa model download dictionary english_us_arpa
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # MFA command: mfa align corpus_dir dictionary_name model_name output_dir
    # For pretrained models, use the model names directly
    cmd = [
        'mfa', 'align',
        corpus_dir,
        dictionary_name,
        model_name,
        output_dir,
        '--clean',
        '--num_jobs', str(num_jobs)
    ]
    
    print(f"Running MFA alignment...")
    print(f"Command: {' '.join(cmd)}")
    print(f"Note: Ensure models are downloaded with:")
    print(f"  mfa model download acoustic {model_name}")
    print(f"  mfa model download dictionary {dictionary_name}")
    
    try:
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True
        )
        print("MFA alignment completed successfully!")
        if result.stdout:
            print(result.stdout)
    except subprocess.CalledProcessError as e:
        print(f"MFA alignment failed with error:")
        print(f"STDOUT: {e.stdout}")
        print(f"STDERR: {e.stderr}")
        if "model" in e.stderr.lower() or "dictionary" in e.stderr.lower():
            print(f"\nHint: You may need to download the models first:")
            print(f"  mfa model download acoustic {model_name}")
            print(f"  mfa model download dictionary {dictionary_name}")
        raise
    except FileNotFoundError:
        raise RuntimeError(
            "MFA command not found. Please install Montreal Forced Aligner:\n"
            "  conda install -c conda-forge montreal-forced-alignment\n"
            "  or\n"
            "  pip install montreal-forced-alignment"
        )
    
    return output_dir


def parse_textgrid(textgrid_path: str, frame_duration: float = 0.01) -> List[Dict]:
    """
    Parse TextGrid file and extract frame-level phonetic labels.
    
    Args:
        textgrid_path: Path to TextGrid file
        frame_duration: Duration of each frame in seconds (default: 0.01 = 10ms)
                       This determines the temporal resolution of the output labels.
                       
                       For Conformer models:
                       - Preprocessor frame shift (hop size): 10ms (0.01s)
                       - Window size: 25ms
                       - Encoder subsampling: 4x
                       - Encoder output frame rate: 40ms (0.04s)
                       
                       Recommended values:
                       - 0.01 (10ms): Matches preprocessor frame rate (fine-grained)
                       - 0.04 (40ms): Matches encoder output frame rate (after 4x subsampling)
    
    Returns:
        List of dictionaries with frame-level phoneme information:
        [
            {
                'frame_idx': 0,
                'start_time': 0.0,
                'end_time': 0.01,
                'phoneme': 'sil',
                'duration': 0.01
            },
            ...
        ]
    """
    if not TEXTGRID_AVAILABLE:
        raise ImportError(
            "TextGrid parsing library not found. Please install one of:\n"
            "  pip install textgrid\n"
            "  pip install praat-textgrids"
        )
    
    try:
        if TEXTGRID_ALT:
            # Using textgrids library
            tg = TextGridAlt(textgrid_path)
            # Find the phone tier
            phone_tier = None
            for tier_name in tg.keys():
                if 'phone' in tier_name.lower() or 'phoneme' in tier_name.lower():
                    phone_tier = tg[tier_name]
                    break
            
            if phone_tier is None:
                # Use first tier if available
                if len(tg.keys()) > 0:
                    phone_tier = tg[list(tg.keys())[0]]
                else:
                    print(f"No tiers found in TextGrid {textgrid_path}")
                    return []
            
            # Get total duration
            total_duration = max(interval.xmax for interval in phone_tier) if phone_tier else 0.0
            
            # Create frame-level labels
            frame_labels = []
            frame_idx = 0
            current_time = 0.0
            
            # Iterate through phone intervals
            for interval in phone_tier:
                interval_start = interval.xmin
                interval_end = interval.xmax
                phoneme = interval.text.strip() if interval.text else 'sil'
                
                # Handle silence or empty intervals
                if not phoneme or phoneme == '':
                    phoneme = 'sil'
                
                # Generate frames for this interval
                while current_time < interval_end and current_time < total_duration:
                    frame_labels.append({
                        'frame_idx': frame_idx,
                        'start_time': current_time,
                        'end_time': min(current_time + frame_duration, interval_end, total_duration),
                        'phoneme': phoneme,
                        'duration': min(frame_duration, interval_end - current_time, total_duration - current_time)
                    })
                    current_time += frame_duration
                    frame_idx += 1
            
            return frame_labels
        else:
            # Using textgrid library
            tg = textgrid.TextGrid.fromFile(textgrid_path)
            
            # Find the phone tier (usually named 'phones' or similar)
            phone_tier = None
            for tier in tg.tiers:
                if 'phone' in tier.name.lower() or 'phoneme' in tier.name.lower():
                    phone_tier = tier
                    break
            
            if phone_tier is None:
                # Try to use the first tier if no phone tier found
                if len(tg.tiers) > 0:
                    phone_tier = tg.tiers[0]
                else:
                    print(f"No tiers found in TextGrid {textgrid_path}")
                    return []
            
            # Get total duration
            total_duration = tg.maxTime
            
            # Create frame-level labels
            frame_labels = []
            frame_idx = 0
            current_time = 0.0
            
            # Iterate through phone intervals
            for interval in phone_tier:
                interval_start = interval.minTime
                interval_end = interval.maxTime
                phoneme = interval.mark.strip() if interval.mark else 'sil'
                
                # Handle silence or empty intervals
                if not phoneme or phoneme == '':
                    phoneme = 'sil'
                
                # Generate frames for this interval
                while current_time < interval_end and current_time < total_duration:
                    frame_labels.append({
                        'frame_idx': frame_idx,
                        'start_time': current_time,
                        'end_time': min(current_time + frame_duration, interval_end, total_duration),
                        'phoneme': phoneme,
                        'duration': min(frame_duration, interval_end - current_time, total_duration - current_time)
                    })
                    current_time += frame_duration
                    frame_idx += 1
            
            return frame_labels
    except Exception as e:
        print(f"Error parsing TextGrid {textgrid_path}: {e}")
        return []


def process_manifest_with_mfa(
    manifest_path: str,
    output_dir: str,
    model_name: str = "english_mfa",
    dictionary_name: str = "english_us_arpa",
    frame_duration: float = 0.01,
    num_jobs: int = 4,
    keep_temp_files: bool = False
):
    """
    Process manifest file and generate frame-level phonetic labels using MFA.
    
    Args:
        manifest_path: Path to input manifest file (JSONL format)
        output_dir: Directory to save output files
        model_name: MFA model name (default: "english_mfa")
        dictionary_name: MFA dictionary name (default: "english_us_arpa")
        frame_duration: Frame duration in seconds (default: 0.01 = 10ms)
                       This determines how to sample the MFA alignments into frames.
                       
                       For Conformer models with 25ms window and 10ms hop:
                       - Use 0.01 (10ms) to match preprocessor frame rate
                       - Use 0.04 (40ms) to match encoder output frame rate (after 4x subsampling)
                       
                       The relationship:
                       - Window size: 25ms (analysis window)
                       - Hop size: 10ms (frame shift = preprocessor frame rate)
                       - Encoder subsampling: 4x
                       - Encoder frame rate: 10ms × 4 = 40ms
        num_jobs: Number of parallel jobs for MFA (default: 4)
        keep_temp_files: Whether to keep temporary corpus directory (default: False)
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load manifest
    print(f"Loading manifest: {manifest_path}")
    manifest_entries = load_manifest(manifest_path)
    print(f"Found {len(manifest_entries)} entries in manifest")
    
    # Create temporary directory for MFA corpus
    temp_dir = tempfile.mkdtemp(prefix='mfa_corpus_')
    corpus_dir = os.path.join(temp_dir, 'corpus')
    audio_dir = os.path.join(temp_dir, 'audio')
    
    try:
        # Prepare corpus for MFA
        print("Preparing corpus for MFA alignment...")
        prepare_mfa_corpus(manifest_entries, corpus_dir, audio_dir)
        print(f"Corpus prepared in: {corpus_dir}")
        
        # Run MFA alignment
        mfa_output_dir = os.path.join(temp_dir, 'mfa_output')
        run_mfa_alignment(
            corpus_dir,
            mfa_output_dir,
            model_name=model_name,
            dictionary_name=dictionary_name,
            num_jobs=num_jobs
        )
        
        # Parse TextGrid files and generate frame-level labels
        print("Parsing TextGrid files and generating frame-level labels...")
        
        # Create mapping from audio paths to TextGrid paths
        audio_to_textgrid = {}
        for root, dirs, files in os.walk(mfa_output_dir):
            for file in files:
                if file.endswith('.TextGrid'):
                    textgrid_path = os.path.join(root, file)
                    # Extract speaker and filename
                    rel_path = os.path.relpath(textgrid_path, mfa_output_dir)
                    parts = rel_path.split(os.sep)
                    if len(parts) >= 2:
                        speaker_id = parts[0]
                        filename = os.path.splitext(parts[1])[0]
                        audio_to_textgrid[(speaker_id, filename)] = textgrid_path
        
        # Process each manifest entry
        output_manifest_path = os.path.join(output_dir, 'phonetic_labels_manifest.json')
        output_manifest = []
        
        processed_count = 0
        failed_count = 0
        
        for entry in tqdm(manifest_entries, desc="Processing alignments"):
            audio_path = entry['audio_filepath']
            text = entry['text']
            
            # Find corresponding TextGrid file
            path_parts = Path(audio_path).parts
            speaker_id = None
            for part in path_parts:
                if part.isdigit() and len(part) == 4:
                    speaker_id = part
                    break
            
            if speaker_id is None:
                speaker_id = "default"
            
            filename = Path(audio_path).stem
            textgrid_key = (speaker_id, filename)
            
            if textgrid_key not in audio_to_textgrid:
                print(f"Warning: TextGrid not found for {audio_path}")
                failed_count += 1
                continue
            
            textgrid_path = audio_to_textgrid[textgrid_key]
            
            # Parse TextGrid
            frame_labels = parse_textgrid(textgrid_path, frame_duration=frame_duration)
            
            if not frame_labels:
                print(f"Warning: No labels extracted from {textgrid_path}")
                failed_count += 1
                continue
            
            # Save frame-level labels for this audio file
            audio_basename = Path(audio_path).stem
            labels_file = os.path.join(output_dir, f"{audio_basename}_phonetic_labels.json")
            
            output_data = {
                'audio_filepath': audio_path,
                'text': text,
                'duration': entry.get('duration', 0),
                'frame_duration': frame_duration,
                'num_frames': len(frame_labels),
                'phonetic_labels': frame_labels
            }
            
            with open(labels_file, 'w') as f:
                json.dump(output_data, f, indent=2)
            
            # Add to output manifest
            output_manifest.append({
                'audio_filepath': audio_path,
                'text': text,
                'duration': entry.get('duration', 0),
                'phonetic_labels_file': labels_file,
                'num_frames': len(frame_labels),
                'frame_duration': frame_duration
            })
            
            processed_count += 1
        
        # Save output manifest
        with open(output_manifest_path, 'w') as f:
            for entry in output_manifest:
                f.write(json.dumps(entry) + '\n')
        
        print(f"\nProcessing complete!")
        print(f"Successfully processed: {processed_count}/{len(manifest_entries)}")
        print(f"Failed: {failed_count}/{len(manifest_entries)}")
        print(f"Output manifest: {output_manifest_path}")
        print(f"Frame-level labels saved in: {output_dir}")
        
    finally:
        # Clean up temporary files
        if not keep_temp_files:
            import shutil
            print(f"Cleaning up temporary directory: {temp_dir}")
            shutil.rmtree(temp_dir, ignore_errors=True)
        else:
            print(f"Temporary files kept in: {temp_dir}")


def main():
    parser = argparse.ArgumentParser(
        description='Generate frame-level phonetic labels using Montreal Forced Aligner'
    )
    parser.add_argument(
        '--manifest',
        type=str,
        required=True,
        help='Path to input manifest file (JSONL format)'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help='Output directory for phonetic labels'
    )
    parser.add_argument(
        '--model_name',
        type=str,
        default='english_mfa',
        help='MFA model name (default: english_mfa)'
    )
    parser.add_argument(
        '--dictionary_name',
        type=str,
        default='english_us_arpa',
        help='MFA dictionary name (default: english_us_arpa)'
    )
    parser.add_argument(
        '--frame_duration',
        type=float,
        default=0.01,
        help='Frame duration in seconds (default: 0.01 = 10ms). '
             'For Conformer models with 25ms window and 10ms hop: '
             'use 0.01 (10ms) for preprocessor frames or 0.04 (40ms) for encoder output frames (after 4x subsampling).'
    )
    parser.add_argument(
        '--num_jobs',
        type=int,
        default=4,
        help='Number of parallel jobs for MFA (default: 4)'
    )
    parser.add_argument(
        '--keep_temp_files',
        action='store_true',
        help='Keep temporary corpus and MFA output files'
    )
    
    args = parser.parse_args()
    
    # Validate inputs
    if not os.path.exists(args.manifest):
        raise FileNotFoundError(f"Manifest file not found: {args.manifest}")
    
    # Process manifest
    process_manifest_with_mfa(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        model_name=args.model_name,
        dictionary_name=args.dictionary_name,
        frame_duration=args.frame_duration,
        num_jobs=args.num_jobs,
        keep_temp_files=args.keep_temp_files
    )


if __name__ == '__main__':
    main()

