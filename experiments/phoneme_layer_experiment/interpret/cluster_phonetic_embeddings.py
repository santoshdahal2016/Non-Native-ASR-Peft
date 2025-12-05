#!/usr/bin/env python3
"""
Script to cluster embeddings from different layers of Conformer CTC Small model
using TIMIT dataset to determine which layers learn phonetic clues.

This script:
1. Loads TIMIT dataset with phoneme alignments
2. Extracts embeddings from each layer of Conformer CTC Small
3. Clusters the embeddings using KMeans
4. Evaluates which layers learn phonetic information by comparing clusters with phoneme labels

Usage:
    python interpret/cluster_phonetic_embeddings.py \
        --timit_root /path/to/TIMIT \
        --model_path stt_en_conformer_ctc_small.nemo \
        --output_dir ./interpret_results \
        --n_clusters 61 \
        --max_samples 1000
"""

import argparse
import os
import json
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict
import soundfile as sf
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, homogeneity_score, completeness_score
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

import nemo.collections.asr as nemo_asr
from nemo.collections.asr.modules.conformer_encoder import ConformerMultiLayerFeatureExtractor


class LayerEmbeddingExtractor:
    """Extract embeddings from different layers of Conformer encoder."""
    
    def __init__(self, model, device='cuda'):
        self.model = model
        self.device = device
        self.model.eval()
        self.model.to(device)
        
        # Get number of encoder layers
        if hasattr(model, 'encoder') and hasattr(model.encoder, 'layers'):
            self.num_layers = len(model.encoder.layers)
        else:
            raise ValueError("Model does not have encoder.layers attribute")
        
        print(f"Model has {self.num_layers} encoder layers")
        
        # Create a single feature extractor that extracts all layers at once
        # This is more efficient and avoids conflicts with the encoder's access registry
        all_layer_indices = list(range(self.num_layers))
        self.feature_extractor = ConformerMultiLayerFeatureExtractor(
            encoder=model.encoder,
            layer_idx_list=all_layer_indices,
            detach=True,
            convert_to_cpu=False
        )
        self.feature_extractor.to(device)
        self.feature_extractor.eval()
    
    def extract_embeddings(self, audio_signal, audio_length):
        """
        Extract embeddings from all layers.
        
        Args:
            audio_signal: Raw audio tensor [B, T] or [T] (will be preprocessed)
            audio_length: Audio length tensor [B] or scalar
            
        Returns:
            dict: {layer_idx: embeddings [B, D, T]}
        """
        # Ensure batch dimension
        if audio_signal.dim() == 1:
            audio_signal = audio_signal.unsqueeze(0)
        
        # Ensure audio_length has batch dimension (must be 1D tensor with shape [batch])
        if isinstance(audio_length, (int, float)):
            audio_length = torch.tensor([audio_length], dtype=torch.long)
        elif isinstance(audio_length, torch.Tensor):
            if audio_length.dim() == 0:  # Scalar tensor (0-dimensional)
                audio_length = audio_length.unsqueeze(0)
            # If it's already 1D, keep it as is
        
        audio_signal = audio_signal.to(self.device)
        audio_length = audio_length.to(self.device)
        
        # Preprocess audio using model's preprocessor
        with torch.no_grad():
            processed_signal, processed_length = self.model.preprocessor(
                input_signal=audio_signal,
                length=audio_length
            )
        
        # Extract all layers in a single forward pass
        with torch.no_grad():
            encoded_list, encoded_len_list = self.feature_extractor(
                audio_signal=processed_signal,
                length=processed_length
            )
            # encoded_list is a list of tensors, one per layer [B, D, T]
            # The order matches layer_idx_list passed to the extractor
        
        # Convert to dictionary indexed by layer
        embeddings = {}
        for idx, layer_idx in enumerate(range(self.num_layers)):
            embeddings[layer_idx] = encoded_list[idx].cpu()  # [B, D, T]
        
        return embeddings


def load_timit_phonemes(timit_root):
    """
    Load TIMIT dataset with phoneme alignments.
    
    TIMIT structure:
    - TIMIT/
      - TRAIN/ or TEST/
        - DR1/ (dialect region)
          - speaker_id/
            - sentence_id.wav
            - sentence_id.PHN (phoneme alignment)
    
    PHN file format:
    start_sample end_sample phoneme
    """
    timit_path = Path(timit_root)
    if not timit_path.exists():
        raise FileNotFoundError(f"TIMIT root directory not found: {timit_root}")
    
    print(f"Searching for TIMIT files in: {timit_path.absolute()}")
    
    data = []
    
    # Process both TRAIN and TEST splits
    for split in ['TRAIN', 'TEST']:
        split_path = timit_path / split
        if not split_path.exists():
            print(f"Warning: {split} directory not found at {split_path.absolute()}, skipping...")
            continue
        
        print(f"Searching in {split_path.absolute()}...")
        
        # Find all .wav files (case-insensitive)
        wav_files_lower = set(split_path.rglob('*.wav'))
        wav_files_upper = set(split_path.rglob('*.WAV'))
        wav_files = list(wav_files_lower | wav_files_upper)  # Union to remove duplicates
        
        print(f"Found {len(wav_files)} .wav/.WAV files in {split}")
        
        for wav_file in tqdm(wav_files, desc=f"Loading {split}"):
            # Try both .PHN and .phn extensions
            phn_file = wav_file.with_suffix('.PHN')
            if not phn_file.exists():
                phn_file = wav_file.with_suffix('.phn')
            
            if not phn_file.exists():
                print(f"Warning: No PHN file for {wav_file}, skipping...")
                continue
            
            # Load phoneme alignments
            phonemes = []
            with open(phn_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) >= 3:
                        start = int(parts[0])
                        end = int(parts[1])
                        phoneme = parts[2]
                        phonemes.append({
                            'start': start,
                            'end': end,
                            'phoneme': phoneme
                        })
            
            if len(phonemes) > 0:
                data.append({
                    'audio_path': str(wav_file),
                    'phonemes': phonemes,
                    'split': split
                })
    
    print(f"Loaded {len(data)} TIMIT utterances")
    
    if len(data) == 0:
        raise ValueError(
            f"No TIMIT utterances found in {timit_root}. "
            "Please check that the path is correct and contains TRAIN/ and/or TEST/ directories "
            "with .WAV and .PHN files."
        )
    
    return data


def align_embeddings_with_phonemes(embeddings, phonemes, sample_rate=16000, frame_shift=0.01):
    """
    Align frame-level embeddings with phoneme labels.
    
    Args:
        embeddings: Tensor [D, T] - embeddings from one layer
        phonemes: List of dict with 'start', 'end', 'phoneme'
        sample_rate: Audio sample rate
        frame_shift: Frame shift in seconds (for CTC models, typically 0.01s)
    
    Returns:
        frame_labels: List of phoneme labels for each frame
        frame_embeddings: Tensor [T, D] - embeddings per frame
    """
    # embeddings is [D, T], transpose to [T, D]
    embeddings = embeddings.transpose(0, 1)  # [T, D]
    T = embeddings.shape[0]
    
    # Convert sample indices to frame indices
    # Frame index = sample_index / (sample_rate * frame_shift)
    frame_labels = ['sil'] * T  # Default to silence
    
    for phn in phonemes:
        start_frame = int(phn['start'] / (sample_rate * frame_shift))
        end_frame = int(phn['end'] / (sample_rate * frame_shift))
        
        # Clamp to valid range
        start_frame = max(0, min(start_frame, T - 1))
        end_frame = max(0, min(end_frame, T))
        
        # Assign phoneme label to frames
        for frame_idx in range(start_frame, end_frame):
            if frame_idx < T:
                frame_labels[frame_idx] = phn['phoneme']
    
    return frame_labels, embeddings


def cluster_and_evaluate(embeddings_dict, phoneme_labels, n_clusters=61, random_state=42):
    """
    Cluster embeddings from each layer and evaluate against phoneme labels.
    
    Args:
        embeddings_dict: {layer_idx: embeddings [N, D]}
        phoneme_labels: List of phoneme labels [N]
        n_clusters: Number of clusters for KMeans
        random_state: Random state for reproducibility
    
    Returns:
        results: Dict with metrics for each layer
    """
    results = {}
    
    # Get unique phonemes for reference
    unique_phonemes = sorted(set(phoneme_labels))
    print(f"Found {len(unique_phonemes)} unique phonemes")
    
    for layer_idx, embeddings in embeddings_dict.items():
        print(f"\nClustering layer {layer_idx}...")
        
        # Fit KMeans
        kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        cluster_labels = kmeans.fit_predict(embeddings)
        
        # Compute metrics
        ari = adjusted_rand_score(phoneme_labels, cluster_labels)
        nmi = normalized_mutual_info_score(phoneme_labels, cluster_labels)
        homogeneity = homogeneity_score(phoneme_labels, cluster_labels)
        completeness = completeness_score(phoneme_labels, cluster_labels)
        
        results[layer_idx] = {
            'adjusted_rand_index': ari,
            'normalized_mutual_info': nmi,
            'homogeneity': homogeneity,
            'completeness': completeness,
            'n_clusters': n_clusters,
            'n_samples': len(embeddings),
            'embedding_dim': embeddings.shape[1]
        }
        
        print(f"Layer {layer_idx} - ARI: {ari:.4f}, NMI: {nmi:.4f}, "
              f"Homogeneity: {homogeneity:.4f}, Completeness: {completeness:.4f}")
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description='Cluster embeddings from Conformer layers to analyze phonetic learning'
    )
    parser.add_argument(
        '--timit_root',
        type=str,
        required=True,
        help='Root directory of TIMIT dataset'
    )
    parser.add_argument(
        '--model_path',
        type=str,
        default='stt_en_conformer_ctc_small.nemo',
        help='Path to Conformer CTC Small model (.nemo file) or use from_pretrained'
    )
    parser.add_argument(
        '--use_pretrained',
        action='store_true',
        help='Use pretrained model from HuggingFace instead of local file'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='./interpret_results',
        help='Output directory for results'
    )
    parser.add_argument(
        '--n_clusters',
        type=int,
        default=61,
        help='Number of clusters for KMeans (TIMIT has 61 phonemes)'
    )
    parser.add_argument(
        '--max_samples',
        type=int,
        default=None,
        help='Maximum number of utterances to process (None for all)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
        help='Device to use (cuda/cpu)'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=1,
        help='Batch size for processing (currently supports 1)'
    )
    parser.add_argument(
        '--sample_rate',
        type=int,
        default=16000,
        help='Audio sample rate'
    )
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load model
    print("Loading Conformer CTC Small model...")
    if args.use_pretrained:
        model = nemo_asr.models.EncDecCTCModelBPE.from_pretrained("nvidia/stt_en_conformer_ctc_small")
    else:
        if not os.path.exists(args.model_path):
            raise FileNotFoundError(f"Model file not found: {args.model_path}")
        model = nemo_asr.models.ASRModel.restore_from(args.model_path)
    
    print(f"Model loaded. Sample rate: {model.cfg.sample_rate}")
    
    # Create embedding extractor
    extractor = LayerEmbeddingExtractor(model, device=args.device)
    
    # Load TIMIT dataset
    print("\nLoading TIMIT dataset...")
    timit_data = load_timit_phonemes(args.timit_root)
    
    if args.max_samples:
        timit_data = timit_data[:args.max_samples]
        print(f"Processing {len(timit_data)} utterances (limited by --max_samples)")
    
    # Extract embeddings and collect frame-level data
    print("\nExtracting embeddings from all layers...")
    all_embeddings = {layer_idx: [] for layer_idx in range(extractor.num_layers)}
    all_phoneme_labels = []
    
    for item in tqdm(timit_data, desc="Processing utterances"):
        # Load audio
        audio, sr = sf.read(item['audio_path'])
        
        # Resample if needed
        if sr != args.sample_rate:
            try:
                import librosa
                audio = librosa.resample(audio, orig_sr=sr, target_sr=args.sample_rate)
                sr = args.sample_rate
            except ImportError:
                print(f"Warning: librosa not available. Skipping resampling. "
                      f"Audio sample rate ({sr}) may not match model ({args.sample_rate})")
                # Continue with original sample rate - model may handle it
        
        # Convert to tensor
        audio_tensor = torch.tensor(audio, dtype=torch.float32)
        audio_length = torch.tensor(len(audio), dtype=torch.long)
        
        # Extract embeddings from all layers
        embeddings = extractor.extract_embeddings(audio_tensor, audio_length)
        
        # Align embeddings with phonemes
        # Use first layer to get frame count (all layers should have same T)
        first_layer_emb = embeddings[0][0]  # [D, T]
        
        frame_labels, frame_embeddings = align_embeddings_with_phonemes(
            first_layer_emb,
            item['phonemes'],
            sample_rate=sr,
            frame_shift=0.01  # Typical for CTC models
        )
        
        # Store frame-level embeddings and labels
        for layer_idx in range(extractor.num_layers):
            layer_emb = embeddings[layer_idx][0]  # [D, T]
            layer_emb = layer_emb.transpose(0, 1)  # [T, D]
            
            # Match frame count (in case of slight mismatches)
            min_frames = min(layer_emb.shape[0], len(frame_labels))
            all_embeddings[layer_idx].append(layer_emb[:min_frames])
        
        all_phoneme_labels.extend(frame_labels[:min_frames])
    
    # Concatenate all embeddings
    print("\nConcatenating embeddings...")
    concatenated_embeddings = {}
    for layer_idx in range(extractor.num_layers):
        if len(all_embeddings[layer_idx]) == 0:
            raise ValueError(
                f"No embeddings extracted for layer {layer_idx}. "
                "This might indicate an issue with audio processing or model forward pass."
            )
        concatenated_embeddings[layer_idx] = torch.cat(all_embeddings[layer_idx], dim=0).numpy()
        print(f"Layer {layer_idx}: {concatenated_embeddings[layer_idx].shape} embeddings")
    
    # Filter out silence frames if desired (optional)
    # For now, we'll keep all frames including silence
    
    # Cluster and evaluate
    print(f"\nClustering embeddings with {args.n_clusters} clusters...")
    results = cluster_and_evaluate(
        concatenated_embeddings,
        all_phoneme_labels,
        n_clusters=args.n_clusters,
        random_state=42
    )
    
    # Save results
    print("\nSaving results...")
    results_df = pd.DataFrame.from_dict(results, orient='index')
    results_df.index.name = 'layer'
    results_df = results_df.sort_index()
    
    results_path = os.path.join(args.output_dir, 'layer_phonetic_analysis.csv')
    results_df.to_csv(results_path)
    print(f"Results saved to: {results_path}")
    
    # Create visualization
    print("\nCreating visualizations...")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    metrics = ['adjusted_rand_index', 'normalized_mutual_info', 'homogeneity', 'completeness']
    metric_names = ['Adjusted Rand Index', 'Normalized Mutual Info', 'Homogeneity', 'Completeness']
    
    for idx, (metric, name) in enumerate(zip(metrics, metric_names)):
        ax = axes[idx // 2, idx % 2]
        ax.plot(results_df.index, results_df[metric], marker='o', linewidth=2, markersize=8)
        ax.set_xlabel('Layer Index', fontsize=12)
        ax.set_ylabel(name, fontsize=12)
        ax.set_title(f'{name} by Layer', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_xticks(results_df.index)
    
    plt.tight_layout()
    plot_path = os.path.join(args.output_dir, 'phonetic_analysis_by_layer.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved to: {plot_path}")
    
    # Find best layer
    best_layer_ari = results_df['adjusted_rand_index'].idxmax()
    best_layer_nmi = results_df['normalized_mutual_info'].idxmax()
    
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Best layer by ARI: Layer {best_layer_ari} (ARI: {results_df.loc[best_layer_ari, 'adjusted_rand_index']:.4f})")
    print(f"Best layer by NMI: Layer {best_layer_nmi} (NMI: {results_df.loc[best_layer_nmi, 'normalized_mutual_info']:.4f})")
    print(f"\nFull results saved to: {results_path}")
    print("="*60)
    
    # Save summary
    summary = {
        'best_layer_ari': int(best_layer_ari),
        'best_layer_nmi': int(best_layer_nmi),
        'best_ari': float(results_df.loc[best_layer_ari, 'adjusted_rand_index']),
        'best_nmi': float(results_df.loc[best_layer_nmi, 'normalized_mutual_info']),
        'num_layers': extractor.num_layers,
        'n_clusters': args.n_clusters,
        'total_frames': len(all_phoneme_labels),
        'num_utterances': len(timit_data)
    }
    
    summary_path = os.path.join(args.output_dir, 'summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to: {summary_path}")


if __name__ == '__main__':
    main()

