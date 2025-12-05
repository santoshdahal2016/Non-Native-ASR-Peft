#!/usr/bin/env python3
"""
Script to extract layer-wise embeddings for specific phonemes and create colored visualizations
using PCA, t-SNE, or UMAP dimensionality reduction.

This script:
1. Loads TIMIT dataset with phoneme alignments
2. Extracts embeddings from each layer for specific phoneme frames only
3. Applies dimensionality reduction (PCA/t-SNE/UMAP)
4. Creates colored visualizations showing phoneme clusters per layer

Usage:
    python interpret/visualize_phoneme_embeddings.py \
        --timit_root /path/to/TIMIT \
        --model_path stt_en_conformer_ctc_small.nemo \
        --output_dir ./interpret_results \
        --phonemes aa ae ah ao aw ax ay b ch d dh eh er ey f g hh ih iy jh k l m n ng ow oy p r s sh t th uh uw v w y z zh \
        --max_samples 500 \
        --method pca \
        --n_components 2
"""

import argparse
import os
import json
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict
import soundfile as sf
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
try:
    from umap import UMAP
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False
    print("Warning: UMAP not available. Install with: pip install umap-learn")

import nemo.collections.asr as nemo_asr
from nemo.collections.asr.modules.conformer_encoder import ConformerMultiLayerFeatureExtractor


class PhonemeEmbeddingExtractor:
    """Extract embeddings for specific phonemes from different layers."""
    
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
        all_layer_indices = list(range(self.num_layers))
        self.feature_extractor = ConformerMultiLayerFeatureExtractor(
            encoder=model.encoder,
            layer_idx_list=all_layer_indices,
            detach=True,
            convert_to_cpu=False
        )
        self.feature_extractor.to(device)
        self.feature_extractor.eval()
    
    def extract_phoneme_embeddings(self, audio_signal, audio_length, phoneme_frames):
        """
        Extract embeddings for specific phoneme frames.
        
        Args:
            audio_signal: Raw audio tensor [B, T] or [T]
            audio_length: Audio length tensor [B] or scalar
            phoneme_frames: List of (frame_idx, phoneme) tuples for frames to extract
            
        Returns:
            dict: {layer_idx: {phoneme: embeddings [N, D]}}
        """
        # Ensure batch dimension
        if audio_signal.dim() == 1:
            audio_signal = audio_signal.unsqueeze(0)
        
        # Ensure audio_length has batch dimension
        if isinstance(audio_length, (int, float)):
            audio_length = torch.tensor([audio_length], dtype=torch.long)
        elif isinstance(audio_length, torch.Tensor):
            if audio_length.dim() == 0:
                audio_length = audio_length.unsqueeze(0)
        
        audio_signal = audio_signal.to(self.device)
        audio_length = audio_length.to(self.device)
        
        # Preprocess audio
        with torch.no_grad():
            processed_signal, processed_length = self.model.preprocessor(
                input_signal=audio_signal,
                length=audio_length
            )
        
        # Extract all layers
        with torch.no_grad():
            encoded_list, encoded_len_list = self.feature_extractor(
                audio_signal=processed_signal,
                length=processed_length
            )
        
        # Extract specific frames for each phoneme
        phoneme_embeddings = {layer_idx: defaultdict(list) for layer_idx in range(self.num_layers)}
        
        for frame_idx, phoneme in phoneme_frames:
            # Get frame from each layer
            for layer_idx in range(self.num_layers):
                # encoded_list[layer_idx] is [B, D, T] where B=1
                layer_emb = encoded_list[layer_idx]  # [B, D, T]
                
                # Take first (and only) batch element: [B, D, T] -> [D, T]
                layer_emb = layer_emb[0]  # [D, T]
                
                # Clamp frame index to valid range
                max_frames = layer_emb.shape[1]  # T dimension
                if frame_idx < max_frames:
                    # Extract frame: [D, T] -> [D] for frame frame_idx
                    frame_embedding = layer_emb[:, frame_idx].cpu().numpy()  # [D]
                    phoneme_embeddings[layer_idx][phoneme].append(frame_embedding)
        
        return phoneme_embeddings


def load_timit_phonemes(timit_root, target_phonemes=None, max_samples=None):
    """Load TIMIT dataset with phoneme alignments, filtering for target phonemes."""
    timit_path = Path(timit_root)
    if not timit_path.exists():
        raise FileNotFoundError(f"TIMIT root directory not found: {timit_root}")
    
    print(f"Searching for TIMIT files in: {timit_path.absolute()}")
    
    data = []
    
    for split in ['TRAIN', 'TEST']:
        split_path = timit_path / split
        if not split_path.exists():
            print(f"Warning: {split} directory not found, skipping...")
            continue
        
        print(f"Searching in {split_path.absolute()}...")
        
        wav_files_lower = set(split_path.rglob('*.wav'))
        wav_files_upper = set(split_path.rglob('*.WAV'))
        wav_files = list(wav_files_lower | wav_files_upper)
        
        print(f"Found {len(wav_files)} .wav/.WAV files in {split}")
        
        for wav_file in tqdm(wav_files, desc=f"Loading {split}"):
            phn_file = wav_file.with_suffix('.PHN')
            if not phn_file.exists():
                phn_file = wav_file.with_suffix('.phn')
            
            if not phn_file.exists():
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
                        
                        # Filter by target phonemes if specified
                        if target_phonemes is None or phoneme in target_phonemes:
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
            
            if max_samples and len(data) >= max_samples:
                break
        
        if max_samples and len(data) >= max_samples:
            break
    
    print(f"Loaded {len(data)} TIMIT utterances")
    return data


def align_phonemes_to_frames(phonemes, sample_rate=16000, 
                              preprocessor_frame_shift=0.01,
                              encoder_subsampling_factor=4):
    """
    Convert phoneme alignments to encoder frame indices.
    
    Accounts for:
    - Preprocessor creates frames at preprocessor_frame_shift (10ms = 0.01s)
    - Encoder subsamples by encoder_subsampling_factor (typically 4x)
    - Final encoder frame rate = preprocessor_frame_shift * encoder_subsampling_factor (40ms = 0.04s)
    
    Args:
        phonemes: List of phoneme dicts with 'start', 'end', 'phoneme'
        sample_rate: Audio sample rate
        preprocessor_frame_shift: Frame shift of preprocessor (default 0.01s = 10ms)
        encoder_subsampling_factor: Subsampling factor of encoder (default 4x)
    
    Returns:
        List of (frame_idx, phoneme) tuples for encoder frame indices
    """
    # Calculate encoder frame shift (after subsampling)
    encoder_frame_shift = preprocessor_frame_shift * encoder_subsampling_factor
    
    frame_phonemes = []
    
    for phn in phonemes:
        # Convert sample indices to seconds
        start_seconds = phn['start'] / sample_rate
        end_seconds = phn['end'] / sample_rate
        
        # Convert to encoder frame indices (after subsampling)
        start_frame = int(start_seconds / encoder_frame_shift)
        end_frame = int(end_seconds / encoder_frame_shift)
        phoneme = phn['phoneme']
        
        # Use middle frame of each phoneme for better representation
        mid_frame = (start_frame + end_frame) // 2
        
        frame_phonemes.append((mid_frame, phoneme))
    
    return frame_phonemes


def reduce_dimensions(embeddings, method='pca', n_components=2, random_state=42):
    """
    Apply dimensionality reduction to embeddings.
    
    Args:
        embeddings: numpy array [N, D]
        method: 'pca', 'tsne', or 'umap'
        n_components: Number of dimensions for output
        random_state: Random seed
    
    Returns:
        Reduced embeddings [N, n_components]
    """
    if method == 'pca':
        reducer = PCA(n_components=n_components, random_state=random_state)
        reduced = reducer.fit_transform(embeddings)
        explained_var = reducer.explained_variance_ratio_
        return reduced, explained_var
    
    elif method == 'tsne':
        reducer = TSNE(n_components=n_components, random_state=random_state, perplexity=30)
        reduced = reducer.fit_transform(embeddings)
        return reduced, None
    
    elif method == 'umap':
        if not HAS_UMAP:
            raise ValueError("UMAP not available. Install with: pip install umap-learn")
        reducer = UMAP(n_components=n_components, random_state=random_state, n_neighbors=15, min_dist=0.1)
        reduced = reducer.fit_transform(embeddings)
        return reduced, None
    
    else:
        raise ValueError(f"Unknown method: {method}. Choose from 'pca', 'tsne', 'umap'")


def create_phoneme_colormap(phonemes):
    """Create a color map for phonemes."""
    unique_phonemes = sorted(set(phonemes))
    n_phonemes = len(unique_phonemes)
    
    # Use a colormap that provides good distinction
    cmap = plt.cm.get_cmap('tab20')
    if n_phonemes > 20:
        cmap = plt.cm.get_cmap('tab20c')
    
    colors = {}
    for idx, phn in enumerate(unique_phonemes):
        colors[phn] = cmap(idx % n_phonemes)
    
    return colors, unique_phonemes


def visualize_layer_embeddings(phoneme_embeddings_dict, output_dir, method='pca', n_components=2):
    """
    Create visualizations for each layer showing phoneme embeddings.
    
    Args:
        phoneme_embeddings_dict: {layer_idx: {phoneme: embeddings [N, D]}}
        output_dir: Directory to save visualizations
        method: Dimensionality reduction method
        n_components: Number of dimensions for visualization (2 or 3)
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Collect all phonemes across all layers
    all_phonemes = set()
    for layer_data in phoneme_embeddings_dict.values():
        all_phonemes.update(layer_data.keys())
    
    colors, unique_phonemes = create_phoneme_colormap(all_phonemes)
    
    # Create visualizations for each layer
    for layer_idx in tqdm(phoneme_embeddings_dict.keys(), desc="Creating visualizations"):
        layer_data = phoneme_embeddings_dict[layer_idx]
        
        # Combine all phoneme embeddings
        all_embeddings = []
        all_labels = []
        
        for phoneme, embeddings in layer_data.items():
            if len(embeddings) > 0:
                all_embeddings.extend(embeddings)
                all_labels.extend([phoneme] * len(embeddings))
        
        if len(all_embeddings) == 0:
            print(f"Warning: No embeddings for layer {layer_idx}, skipping...")
            continue
        
        all_embeddings = np.array(all_embeddings)
        
        # Reduce dimensions
        try:
            reduced, explained_var = reduce_dimensions(
                all_embeddings, 
                method=method, 
                n_components=n_components,
                random_state=42
            )
        except Exception as e:
            print(f"Error reducing dimensions for layer {layer_idx}: {e}")
            continue
        
        # Create visualization
        if n_components == 2:
            fig, ax = plt.subplots(figsize=(12, 10))
        else:
            from mpl_toolkits.mplot3d import Axes3D
            fig = plt.figure(figsize=(12, 10))
            ax = fig.add_subplot(111, projection='3d')
        
        # Plot each phoneme with different color
        for phoneme in unique_phonemes:
            mask = np.array(all_labels) == phoneme
            if np.any(mask):
                if n_components == 2:
                    ax.scatter(reduced[mask, 0], reduced[mask, 1], 
                             c=[colors[phoneme]], label=phoneme, alpha=0.6, s=30)
                else:
                    ax.scatter(reduced[mask, 0], reduced[mask, 1], reduced[mask, 2],
                             c=[colors[phoneme]], label=phoneme, alpha=0.6, s=30)
        
        ax.set_title(f'Layer {layer_idx} - Phoneme Embeddings ({method.upper()})', 
                    fontsize=14, fontweight='bold')
        
        if n_components == 2:
            ax.set_xlabel(f'{method.upper()} Component 1', fontsize=12)
            ax.set_ylabel(f'{method.upper()} Component 2', fontsize=12)
        else:
            ax.set_xlabel(f'{method.upper()} Component 1', fontsize=12)
            ax.set_ylabel(f'{method.upper()} Component 2', fontsize=12)
            ax.set_zlabel(f'{method.upper()} Component 3', fontsize=12)
        
        if explained_var is not None:
            var_text = f'Explained Variance: {explained_var[0]:.2%} + {explained_var[1]:.2%} = {sum(explained_var):.2%}'
            ax.text(0.02, 0.98, var_text, transform=ax.transAxes, 
                   verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # Add legend (limit to avoid overcrowding)
        if len(unique_phonemes) <= 30:
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', ncol=1, fontsize=8)
        else:
            # Show only most frequent phonemes in legend
            phoneme_counts = {phn: len(layer_data.get(phn, [])) for phn in unique_phonemes}
            top_phonemes = sorted(phoneme_counts.items(), key=lambda x: x[1], reverse=True)[:20]
            top_phoneme_set = set([phn for phn, _ in top_phonemes])
            # Create dummy scatter points for legend
            handles = []
            labels = []
            for phoneme in unique_phonemes:
                if phoneme in top_phoneme_set:
                    handles.append(plt.Line2D([0], [0], marker='o', color='w', 
                                             markerfacecolor=colors[phoneme], markersize=8, alpha=0.6))
                    labels.append(phoneme)
            ax.legend(handles, labels, bbox_to_anchor=(1.05, 1), loc='upper left', ncol=1, fontsize=8)
        
        plt.tight_layout()
        
        # Save figure
        output_path = os.path.join(output_dir, f'layer_{layer_idx}_phoneme_embeddings_{method}.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved visualization for layer {layer_idx} to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Extract and visualize phoneme embeddings from Conformer layers'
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
        help='Path to Conformer CTC Small model (.nemo file)'
    )
    parser.add_argument(
        '--use_pretrained',
        action='store_true',
        help='Use pretrained model from HuggingFace'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='./interpret_results',
        help='Output directory for results'
    )
    parser.add_argument(
        '--phonemes',
        type=str,
        nargs='+',
        default=None,
        help='List of phonemes to extract (default: all phonemes)'
    )
    parser.add_argument(
        '--max_samples',
        type=int,
        default=None,
        help='Maximum number of utterances to process'
    )
    parser.add_argument(
        '--method',
        type=str,
        default='pca',
        choices=['pca', 'tsne', 'umap'],
        help='Dimensionality reduction method'
    )
    parser.add_argument(
        '--n_components',
        type=int,
        default=2,
        choices=[2, 3],
        help='Number of dimensions for visualization (2 or 3)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
        help='Device to use'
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
    
    # Create extractor
    extractor = PhonemeEmbeddingExtractor(model, device=args.device)
    
    # Load TIMIT dataset
    print("\nLoading TIMIT dataset...")
    timit_data = load_timit_phonemes(
        args.timit_root, 
        target_phonemes=set(args.phonemes) if args.phonemes else None,
        max_samples=args.max_samples
    )
    
    if len(timit_data) == 0:
        raise ValueError("No TIMIT utterances found!")
    
    # Extract phoneme embeddings
    print("\nExtracting phoneme embeddings from all layers...")
    all_phoneme_embeddings = {layer_idx: defaultdict(list) for layer_idx in range(extractor.num_layers)}
    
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
                print(f"Warning: librosa not available. Skipping resampling.")
        
        # Convert to tensor
        audio_tensor = torch.tensor(audio, dtype=torch.float32)
        audio_length = torch.tensor(len(audio), dtype=torch.long)
        
        # Get frame indices for phonemes
        # Account for 4x subsampling in Conformer encoder
        phoneme_frames = align_phonemes_to_frames(
            item['phonemes'],
            sample_rate=sr,
            preprocessor_frame_shift=0.01,  # 10ms preprocessor frame shift
            encoder_subsampling_factor=4    # 4x subsampling in encoder
        )
        
        if len(phoneme_frames) == 0:
            continue
        
        # Extract embeddings for these phoneme frames
        phoneme_embeddings = extractor.extract_phoneme_embeddings(
            audio_tensor,
            audio_length,
            phoneme_frames
        )
        
        # Accumulate embeddings
        for layer_idx in range(extractor.num_layers):
            for phoneme, embeddings in phoneme_embeddings[layer_idx].items():
                all_phoneme_embeddings[layer_idx][phoneme].extend(embeddings)
    
    # Convert lists to numpy arrays
    print("\nPreparing embeddings for visualization...")
    for layer_idx in range(extractor.num_layers):
        for phoneme in list(all_phoneme_embeddings[layer_idx].keys()):
            if len(all_phoneme_embeddings[layer_idx][phoneme]) > 0:
                all_phoneme_embeddings[layer_idx][phoneme] = np.array(
                    all_phoneme_embeddings[layer_idx][phoneme]
                )
            else:
                del all_phoneme_embeddings[layer_idx][phoneme]
    
    # Print statistics
    print("\nPhoneme embedding statistics:")
    for layer_idx in range(extractor.num_layers):
        layer_data = all_phoneme_embeddings[layer_idx]
        total_frames = sum(len(emb) for emb in layer_data.values())
        print(f"Layer {layer_idx}: {len(layer_data)} phonemes, {total_frames} total frames")
    
    # Create visualizations
    print(f"\nCreating visualizations using {args.method.upper()}...")
    visualize_layer_embeddings(
        all_phoneme_embeddings,
        args.output_dir,
        method=args.method,
        n_components=args.n_components
    )
    
    # Save summary
    summary = {
        'num_layers': extractor.num_layers,
        'method': args.method,
        'n_components': args.n_components,
        'phonemes': sorted(set().union(*[layer_data.keys() for layer_data in all_phoneme_embeddings.values()])),
        'phoneme_counts': {
            layer_idx: {phn: len(emb) for phn, emb in layer_data.items()}
            for layer_idx, layer_data in all_phoneme_embeddings.items()
        }
    }
    
    summary_path = os.path.join(args.output_dir, 'phoneme_embedding_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nSummary saved to: {summary_path}")
    print(f"Visualizations saved to: {args.output_dir}")


if __name__ == '__main__':
    main()

