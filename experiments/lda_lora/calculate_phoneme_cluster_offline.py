#!/usr/bin/env python3
"""
Calculate native phoneme centroids from timestamped phoneme labels.

This script:
1. Loads a frozen Conformer model
2. Processes all audio files with phoneme labels
3. Extracts embeddings from specified layers (typically 5-6)
4. Aligns embeddings with phoneme labels using timestamps
5. Computes centroids (mean embeddings) for each phoneme
6. Saves centroids for use in LoRA training

Usage:
    python calculate_phoneme_cluster_offline.py --config config.yaml
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List
from collections import defaultdict
import torch
import numpy as np
import yaml
from tqdm import tqdm

from nemo.utils import logging

from utils import (
    load_model,
    load_audio,
    load_phoneme_labels,
    get_all_phoneme_label_files,
    create_feature_extractor,
    extract_layer_embeddings,
    align_embeddings_with_phonemes,
    get_encoder_frame_duration,
    compute_phoneme_centroids
)


def process_audio_file(
    model,
    feature_extractor,
    label_file: str,
    extraction_layers: List[int],
    device: str = "cuda"
) -> Dict[str, List[np.ndarray]]:
    """
    Process a single audio file and extract phoneme-aligned embeddings.
    
    Args:
        model: NeMo EncDecCTCModel
        feature_extractor: ConformerMultiLayerFeatureExtractor
        label_file: Path to phoneme label JSON file
        extraction_layers: List of layer indices to extract embeddings from
        device: Device to use
    
    Returns:
        Dictionary mapping phoneme -> list of embedding arrays
    """
    # Load phoneme labels
    labels = load_phoneme_labels(label_file)
    audio_path = labels.get('audio_path', '')
    frame_duration = labels.get('frame_duration', 0.04)
    phoneme_labels = labels.get('phoneme_labels', [])
    
    if not audio_path or not os.path.exists(audio_path):
        logging.warning(f"Audio file not found: {audio_path}")
        return {}
    
    # Load audio
    try:
        audio_signal = load_audio(audio_path)
        audio_length = torch.tensor([len(audio_signal)], dtype=torch.long)
    except Exception as e:
        logging.warning(f"Error loading audio {audio_path}: {e}")
        return {}
    
    # Extract embeddings from specified layers
    try:
        layer_embeddings = extract_layer_embeddings(
            model,
            feature_extractor,
            audio_signal,
            audio_length,
            device=device
        )
    except Exception as e:
        logging.warning(f"Error extracting embeddings for {audio_path}: {e}")
        return {}
    
    # Aggregate embeddings across extraction layers (average if multiple layers)
    if len(extraction_layers) > 1:
        # Average embeddings from multiple layers
        embeddings_list = []
        for layer_idx in extraction_layers:
            if layer_idx in layer_embeddings:
                emb = layer_embeddings[layer_idx][0]  # [D, T], take first batch
                embeddings_list.append(emb)
        
        if embeddings_list:
            # Stack and average: [num_layers, D, T] -> [D, T]
            stacked = torch.stack(embeddings_list, dim=0)
            combined_embeddings = torch.mean(stacked, dim=0)  # [D, T]
        else:
            logging.warning(f"No embeddings found for layers {extraction_layers}")
            return {}
    else:
        # Single layer
        layer_idx = extraction_layers[0]
        if layer_idx not in layer_embeddings:
            logging.warning(f"Layer {layer_idx} not found in embeddings")
            return {}
        combined_embeddings = layer_embeddings[layer_idx][0]  # [D, T]
    
    # Align embeddings with phonemes
    aligned = align_embeddings_with_phonemes(
        combined_embeddings,
        phoneme_labels,
        frame_duration,
        audio_path=audio_path
    )
    
    # Group embeddings by phoneme
    embeddings_by_phoneme = defaultdict(list)
    for frame_idx, phoneme in aligned:
        # Extract embedding for this frame: [D, T] -> [D]
        embedding = combined_embeddings[:, frame_idx].cpu().numpy()
        embeddings_by_phoneme[phoneme].append(embedding)
    
    return dict(embeddings_by_phoneme)


def calculate_phoneme_centroids(
    model_path: str,
    phoneme_labels_dir: str,
    extraction_layers: List[int],
    output_path: str,
    min_samples_per_phoneme: int = 10,
    device: str = "cuda",
    max_files: int = None
) -> Dict[str, np.ndarray]:
    """
    Calculate phoneme centroids from native speech data.
    
    Args:
        model_path: Path to NeMo model
        phoneme_labels_dir: Directory containing phoneme label JSON files
        extraction_layers: List of layer indices to extract embeddings from
        output_path: Path to save centroids
        min_samples_per_phoneme: Minimum number of samples required per phoneme
        device: Device to use
        max_files: Maximum number of files to process (for testing)
    
    Returns:
        Dictionary mapping phoneme -> centroid embedding
    """
    logging.info("=" * 60)
    logging.info("Calculating Native Phoneme Centroids")
    logging.info("=" * 60)
    
    # Load model
    model = load_model(model_path, device=device)
    
    # Get frame duration
    frame_duration = get_encoder_frame_duration(model)
    logging.info(f"Encoder frame duration: {frame_duration * 1000:.1f}ms")
    
    # Create feature extractor
    feature_extractor = create_feature_extractor(model, extraction_layers, device=device)
    logging.info(f"Extracting embeddings from layers: {extraction_layers}")
    
    # Get all phoneme label files
    label_files = get_all_phoneme_label_files(phoneme_labels_dir)
    logging.info(f"Found {len(label_files)} phoneme label files")
    
    if max_files:
        label_files = label_files[:max_files]
        logging.info(f"Processing first {max_files} files (for testing)")
    
    # Aggregate embeddings across all files
    all_embeddings_by_phoneme = defaultdict(list)
    
    # Process files
    for label_file in tqdm(label_files, desc="Processing audio files"):
        embeddings_by_phoneme = process_audio_file(
            model,
            feature_extractor,
            label_file,
            extraction_layers,
            device=device
        )
        
        # Aggregate
        for phoneme, embeddings in embeddings_by_phoneme.items():
            all_embeddings_by_phoneme[phoneme].extend(embeddings)
    
    # Filter phonemes with insufficient samples
    filtered_embeddings = {}
    for phoneme, embeddings in all_embeddings_by_phoneme.items():
        if len(embeddings) >= min_samples_per_phoneme:
            filtered_embeddings[phoneme] = embeddings
        else:
            logging.warning(
                f"Phoneme {phoneme}: Only {len(embeddings)} samples "
                f"(minimum: {min_samples_per_phoneme}), skipping"
            )
    
    logging.info(f"Computing centroids for {len(filtered_embeddings)} phonemes...")
    
    # Compute centroids
    centroids = compute_phoneme_centroids(filtered_embeddings)
    
    # Save centroids
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save as PyTorch tensor dictionary
    centroids_tensor = {k: torch.from_numpy(v) for k, v in centroids.items()}
    torch.save(centroids_tensor, output_path)
    logging.info(f"Saved centroids to: {output_path}")
    
    # Also save as JSON with metadata
    metadata = {
        'num_phonemes': len(centroids),
        'extraction_layers': extraction_layers,
        'frame_duration': frame_duration,
        'phonemes': list(centroids.keys()),
        'embedding_dim': centroids[list(centroids.keys())[0]].shape[0] if centroids else None,
        'samples_per_phoneme': {
            phoneme: len(all_embeddings_by_phoneme[phoneme])
            for phoneme in centroids.keys()
        }
    }
    
    metadata_path = output_path.with_suffix('.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    logging.info(f"Saved metadata to: {metadata_path}")
    
    # Print summary
    logging.info("=" * 60)
    logging.info("Summary:")
    logging.info(f"  Total phonemes: {len(centroids)}")
    logging.info(f"  Embedding dimension: {metadata['embedding_dim']}")
    logging.info(f"  Extraction layers: {extraction_layers}")
    logging.info("=" * 60)
    
    return centroids


def main():
    parser = argparse.ArgumentParser(
        description='Calculate native phoneme centroids from timestamped labels'
    )
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='Path to config.yaml file'
    )
    parser.add_argument(
        '--model_path',
        type=str,
        default=None,
        help='Override model path from config'
    )
    parser.add_argument(
        '--phoneme_labels_dir',
        type=str,
        default=None,
        help='Override phoneme labels directory from config'
    )
    parser.add_argument(
        '--output_path',
        type=str,
        default=None,
        help='Override output path from config'
    )
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='Override device from config (cuda or cpu)'
    )
    parser.add_argument(
        '--max_files',
        type=int,
        default=None,
        help='Maximum number of files to process (for testing)'
    )
    
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Get parameters from config or args
    model_path = args.model_path or config['model']['path']
    phoneme_labels_dir = args.phoneme_labels_dir or config['phoneme_clusters']['phoneme_labels_dir']
    output_path = args.output_path or config['phoneme_clusters']['output_path']
    extraction_layers = config['phoneme_clusters']['extraction_layers']
    min_samples_per_phoneme = config['phoneme_clusters'].get('min_samples_per_phoneme', 10)
    device = args.device or config.get('hardware', {}).get('device', 'cuda')
    
    # Validate paths
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not os.path.exists(phoneme_labels_dir):
        raise FileNotFoundError(f"Phoneme labels directory not found: {phoneme_labels_dir}")
    
    # Calculate centroids
    centroids = calculate_phoneme_centroids(
        model_path=model_path,
        phoneme_labels_dir=phoneme_labels_dir,
        extraction_layers=extraction_layers,
        output_path=output_path,
        min_samples_per_phoneme=min_samples_per_phoneme,
        device=device,
        max_files=args.max_files
    )
    
    logging.info("Done!")


if __name__ == '__main__':
    main()

