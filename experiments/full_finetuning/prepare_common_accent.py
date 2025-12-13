"""
Download and prepare DTU54DL/common-accent dataset for NeMo training.

Usage:
    pip install pandas pyarrow soundfile huggingface_hub
    python prepare_common_accent.py --output_dir /mnt/diyo_data/datasets/common_accent
"""

import argparse
import json
import os
from pathlib import Path
from tqdm import tqdm
import io


def download_and_prepare_dataset(output_dir: str, train_ratio: float = 0.9):
    """Download common-accent dataset and create NeMo manifests."""
    import pandas as pd
    import soundfile as sf
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    
    output_dir = Path(output_dir)
    audio_dir = output_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    
    print("Downloading DTU54DL/common-accent parquet file...")
    
    # Download the parquet file
    parquet_path = hf_hub_download(
        repo_id="DTU54DL/common-accent",
        filename="data/train-00000-of-00001-fc6c4977ae9f62c1.parquet",
        repo_type="dataset"
    )
    
    print(f"Loading parquet file: {parquet_path}")
    table = pq.read_table(parquet_path)
    df = table.to_pandas()
    
    print(f"Dataset loaded: {len(df)} samples")
    print(f"Columns: {df.columns.tolist()}")
    
    # Shuffle dataframe
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Split into train/val
    split_idx = int(len(df) * train_ratio)
    train_df = df.iloc[:split_idx]
    val_df = df.iloc[split_idx:]
    
    print(f"Train samples: {len(train_df)}")
    print(f"Validation samples: {len(val_df)}")
    
    def process_split(data_df, split_name: str):
        """Process a data split and create manifest."""
        manifest_path = output_dir / f"{split_name}_manifest.json"
        entries = []
        
        print(f"\nProcessing {split_name} split...")
        for idx, row in enumerate(tqdm(data_df.itertuples(), total=len(data_df), desc=f"Processing {split_name}")):
            # Extract audio - it's stored as a dict with 'bytes' and 'path'
            audio_data = row.audio
            
            # Audio is stored as bytes in the parquet
            if isinstance(audio_data, dict):
                audio_bytes = audio_data.get('bytes')
                if audio_bytes:
                    # Decode audio from bytes
                    audio_array, sample_rate = sf.read(io.BytesIO(audio_bytes))
                else:
                    print(f"Warning: No audio bytes for sample {idx}")
                    continue
            else:
                print(f"Warning: Unexpected audio format for sample {idx}: {type(audio_data)}")
                continue
            
            # Save audio file
            audio_filename = f"{split_name}_{idx:06d}.wav"
            audio_path = audio_dir / audio_filename
            sf.write(str(audio_path), audio_array, sample_rate)
            
            # Get text and accent
            text = getattr(row, 'sentence', '') or getattr(row, 'text', '')
            accent = getattr(row, 'accent', 'unknown')
            
            # Normalize text (lowercase, basic cleanup)
            text = str(text).strip().lower()
            
            # Calculate duration
            duration = len(audio_array) / sample_rate
            
            # Create manifest entry
            entry = {
                "audio_filepath": str(audio_path),
                "text": text,
                "duration": round(duration, 4),
                "accent": accent,
                "sample_rate": sample_rate
            }
            entries.append(entry)
        
        # Write manifest
        with open(manifest_path, "w") as f:
            for entry in entries:
                f.write(json.dumps(entry) + "\n")
        
        print(f"Manifest saved to: {manifest_path}")
        return manifest_path
    
    train_manifest = process_split(train_df, "train")
    val_manifest = process_split(val_df, "val")
    
    print("\n" + "="*50)
    print("Dataset preparation complete!")
    print(f"Train manifest: {train_manifest}")
    print(f"Val manifest: {val_manifest}")
    print("="*50)
    
    return str(train_manifest), str(val_manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare common-accent dataset for NeMo")
    parser.add_argument("--output_dir", type=str, default="/mnt/diyo_data/datasets/common_accent",
                        help="Directory to save the prepared dataset")
    parser.add_argument("--train_ratio", type=float, default=0.9,
                        help="Ratio of data to use for training (rest for validation)")
    
    args = parser.parse_args()
    
    download_and_prepare_dataset(args.output_dir, args.train_ratio)
