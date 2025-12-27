"""
Utility functions for LDA-Guided LoRA adaptation.
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import torch
import numpy as np
from collections import defaultdict

try:
    import soundfile as sf
except ImportError:
    try:
        import librosa
    except ImportError:
        raise ImportError("Please install soundfile or librosa: pip install soundfile librosa")

from nemo.collections.asr.models import EncDecCTCModel
from nemo.collections.asr.modules.conformer_encoder import ConformerMultiLayerFeatureExtractor
from nemo.utils import logging


def load_audio(audio_path: str, sample_rate: int = 16000) -> torch.Tensor:
    """
    Load audio file and return as tensor.
    
    Automatically resamples to target sample_rate if needed.
    """
    try:
        import librosa
        # Use librosa.load which automatically handles resampling
        audio, sr = librosa.load(audio_path, sr=sample_rate, mono=True)
        return torch.tensor(audio, dtype=torch.float32)
    except ImportError:
        # Fallback to soundfile + resampling
        try:
            audio, sr = sf.read(audio_path)
            # Convert to mono if stereo
            if len(audio.shape) > 1:
                audio = audio.mean(axis=1)
            
            # Resample if needed
            if sr != sample_rate:
                try:
                    import librosa
                    audio = librosa.resample(audio, orig_sr=sr, target_sr=sample_rate)
                except ImportError:
                    logging.warning(
                        f"Audio sample rate {sr} != {sample_rate}, but librosa not available for resampling. "
                        f"Audio may have incorrect sample rate."
                    )
            
            return torch.tensor(audio, dtype=torch.float32)
        except Exception as e:
            raise RuntimeError(f"Failed to load audio from {audio_path}: {e}")


def load_model(model_path: str, device: str = "cuda") -> EncDecCTCModel:
    """Load NeMo Conformer model."""
    logging.info(f"Loading model from: {model_path}")
    model = EncDecCTCModel.restore_from(restore_path=model_path, map_location=device)
    model = model.to(device)
    model.eval()
    return model


def get_encoder_frame_duration(model: EncDecCTCModel) -> float:
    """
    Get the actual frame duration at encoder/decoder output, accounting for temporal subsampling.
    
    Returns:
        Frame duration in seconds at encoder output (typically 0.04 for 40ms frames)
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


def create_feature_extractor(model: EncDecCTCModel, layer_indices: List[int], device: str = "cuda"):
    """
    Create a feature extractor for specific encoder layers.
    
    Args:
        model: NeMo EncDecCTCModel
        layer_indices: List of layer indices to extract (0-indexed)
        device: Device to use
    
    Returns:
        ConformerMultiLayerFeatureExtractor
    """
    feature_extractor = ConformerMultiLayerFeatureExtractor(
        encoder=model.encoder,
        layer_idx_list=layer_indices,
        detach=True,
        convert_to_cpu=False
    )
    feature_extractor.to(device)
    feature_extractor.eval()
    return feature_extractor


def extract_layer_embeddings(
    model: EncDecCTCModel,
    feature_extractor: ConformerMultiLayerFeatureExtractor,
    audio_signal: torch.Tensor,
    audio_length: torch.Tensor,
    device: str = "cuda"
) -> Dict[int, torch.Tensor]:
    """
    Extract embeddings from specified layers.
    
    Args:
        model: NeMo EncDecCTCModel
        feature_extractor: ConformerMultiLayerFeatureExtractor
        audio_signal: Audio tensor [B, T] or [T]
        audio_length: Audio length tensor [B] or scalar
        device: Device to use
    
    Returns:
        Dictionary mapping layer_idx to embeddings [B, D, T]
    """
    # Ensure batch dimension
    if audio_signal.dim() == 1:
        audio_signal = audio_signal.unsqueeze(0)
    
    # Ensure audio_length has batch dimension
    if isinstance(audio_length, (int, float)):
        audio_length = torch.tensor([audio_length], dtype=torch.long)
    elif isinstance(audio_length, torch.Tensor) and audio_length.dim() == 0:
        audio_length = audio_length.unsqueeze(0)
    
    audio_signal = audio_signal.to(device)
    audio_length = audio_length.to(device)
    
    # Preprocess audio
    with torch.no_grad():
        processed_signal, processed_length = model.preprocessor(
            input_signal=audio_signal,
            length=audio_length
        )
        
        # Extract layer features
        encoded_list, encoded_len_list = feature_extractor(
            audio_signal=processed_signal,
            length=processed_length
        )
    
    # Convert to dictionary indexed by layer
    # Note: encoded_list order matches layer_idx_list passed to feature_extractor
    embeddings = {}
    layer_indices = feature_extractor.layer_idx_list
    for idx, layer_idx in enumerate(layer_indices):
        embeddings[layer_idx] = encoded_list[idx].cpu()  # [B, D, T]
    
    return embeddings


def load_phoneme_labels(label_path: str) -> Dict:
    """Load phoneme labels from JSON file."""
    with open(label_path, 'r') as f:
        return json.load(f)


def align_embeddings_with_phonemes(
    embeddings: torch.Tensor,
    phoneme_labels: List[Dict],
    frame_duration: float,
    audio_path: str = ""
) -> List[Tuple[int, str]]:
    """
    Align frame-level embeddings with phoneme labels using timestamps.
    
    Args:
        embeddings: Embeddings tensor [D, T] or [B, D, T]
        phoneme_labels: List of dicts with 'start', 'end', 'phoneme' keys
        frame_duration: Duration of each frame in seconds
        audio_path: Path to audio file (for logging)
    
    Returns:
        List of (frame_idx, phoneme) tuples
    """
    # Handle batch dimension
    if embeddings.dim() == 3:
        embeddings = embeddings[0]  # Take first batch
    
    # Transpose to [T, D] if needed
    if embeddings.shape[0] != embeddings.shape[-1]:
        # Assume [D, T] format, transpose to [T, D]
        if embeddings.shape[0] < embeddings.shape[1]:
            embeddings = embeddings.transpose(0, 1)
    
    T = embeddings.shape[0]  # Number of frames
    
    # Create frame-to-phoneme mapping
    frame_phonemes = ['<blank>'] * T
    
    for label in phoneme_labels:
        start_time = label['start']
        end_time = label['end']
        phoneme = label['phoneme']
        
        # Convert timestamps to frame indices
        start_frame = int(start_time / frame_duration)
        end_frame = int(end_time / frame_duration)
        
        # Clamp to valid range
        start_frame = max(0, min(start_frame, T - 1))
        end_frame = max(0, min(end_frame, T))
        
        # Assign phoneme to frames
        for frame_idx in range(start_frame, end_frame):
            if frame_idx < T:
                frame_phonemes[frame_idx] = phoneme
    
    # Return list of (frame_idx, phoneme) tuples, excluding blank tokens
    aligned = []
    for frame_idx, phoneme in enumerate(frame_phonemes):
        if phoneme not in ['<blank>', '<pad>', '<unk>', '<bos>', '<eos>']:
            aligned.append((frame_idx, phoneme))
    
    return aligned


def get_all_phoneme_label_files(labels_dir: str) -> List[str]:
    """Get all phoneme label JSON files from directory."""
    labels_dir = Path(labels_dir)
    label_files = list(labels_dir.glob("*_phoneme_labels.json"))
    return sorted([str(f) for f in label_files])


def compute_phoneme_centroids(
    embeddings_by_phoneme: Dict[str, List[np.ndarray]]
) -> Dict[str, np.ndarray]:
    """
    Compute centroids (mean embeddings) for each phoneme.
    
    Args:
        embeddings_by_phoneme: Dictionary mapping phoneme -> list of embedding arrays
    
    Returns:
        Dictionary mapping phoneme -> centroid embedding
    """
    centroids = {}
    for phoneme, embeddings in embeddings_by_phoneme.items():
        if len(embeddings) > 0:
            # Stack embeddings and compute mean
            stacked = np.stack(embeddings)  # [N, D]
            centroid = np.mean(stacked, axis=0)  # [D]
            centroids[phoneme] = centroid
            logging.info(f"Phoneme {phoneme}: {len(embeddings)} samples, centroid shape {centroid.shape}")
        else:
            logging.warning(f"Phoneme {phoneme}: No embeddings found")
    
    return centroids


def compute_lda_score(
    embeddings: np.ndarray,
    phoneme_labels: List[str],
    centroids: Dict[str, np.ndarray]
) -> np.ndarray:
    """
    Compute LDA discriminability score for each frame.
    
    LDA score measures how well-separated a frame's embedding is from other phoneme clusters.
    High score = well-separated (correctly pronounced)
    Low score = confusing (mispronounced)
    
    Args:
        embeddings: Frame embeddings [T, D] or [D, T]
        phoneme_labels: List of phoneme labels per frame (length T)
        centroids: Dictionary mapping phoneme -> centroid embedding [D]
    
    Returns:
        LDA scores per frame [T]
    """
    # Ensure [T, D] format
    if embeddings.shape[0] != len(phoneme_labels):
        if embeddings.shape[1] == len(phoneme_labels):
            embeddings = embeddings.transpose(0, 1)  # [D, T] -> [T, D]
    
    T, D = embeddings.shape
    scores = np.zeros(T)
    
    # Group embeddings by phoneme
    phoneme_groups = defaultdict(list)
    for t, phoneme in enumerate(phoneme_labels):
        if phoneme in centroids:
            phoneme_groups[phoneme].append(t)
    
    # Compute LDA score for each frame
    for t in range(T):
        phoneme = phoneme_labels[t]
        if phoneme not in centroids:
            scores[t] = 0.0  # Unknown phoneme, mark as confusing
            continue
        
        # Get embedding for this frame
        emb = embeddings[t]  # [D]
        centroid = centroids[phoneme]  # [D]
        
        # Within-class variance: distance from own centroid
        within_class_dist = np.linalg.norm(emb - centroid) ** 2
        
        # Between-class variance: minimum distance to other centroids
        between_class_dists = []
        for other_phoneme, other_centroid in centroids.items():
            if other_phoneme != phoneme:
                dist = np.linalg.norm(emb - other_centroid) ** 2
                between_class_dists.append(dist)
        
        if len(between_class_dists) > 0:
            min_between_dist = min(between_class_dists)
            # LDA score: ratio of between-class to within-class separation
            # Higher score = better separation
            if within_class_dist > 0:
                scores[t] = min_between_dist / (within_class_dist + 1e-8)
            else:
                scores[t] = min_between_dist
        else:
            scores[t] = 0.0
    
    return scores


def compute_residual_targets(
    embeddings: torch.Tensor,
    phoneme_labels: List[str],
    centroids: Dict[str, torch.Tensor],
    lda_scores: np.ndarray,
    lda_threshold: float = 0.5
) -> torch.Tensor:
    """
    Compute residual targets for LoRA supervision.
    
    Non-confusing frames (high LDA score): residual = 0
    Confusing frames (low LDA score): residual = centroid - current_embedding
    
    Args:
        embeddings: Frame embeddings [T, D] or [B, T, D]
        phoneme_labels: List of phoneme labels per frame (length T)
        centroids: Dictionary mapping phoneme -> centroid tensor [D]
        lda_scores: LDA scores per frame [T]
        lda_threshold: Threshold below which frames are considered confusing
    
    Returns:
        Residual targets [T, D] or [B, T, D]
    """
    # Handle batch dimension
    if embeddings.dim() == 3:
        B, T, D = embeddings.shape
        batch_mode = True
    else:
        T, D = embeddings.shape
        B = 1
        embeddings = embeddings.unsqueeze(0)
        batch_mode = False
    
    # Initialize residual targets to zero
    residual_targets = torch.zeros_like(embeddings)  # [B, T, D]
    
    for b in range(B):
        for t in range(T):
            phoneme = phoneme_labels[t] if not batch_mode else phoneme_labels[b * T + t]
            lda_score = lda_scores[t] if not batch_mode else lda_scores[b * T + t]
            
            # Check if frame is confusing
            if lda_score < lda_threshold and phoneme in centroids:
                # Confusing frame: target = centroid - current embedding
                centroid = centroids[phoneme].to(embeddings.device)  # [D]
                current_emb = embeddings[b, t]  # [D]
                residual_targets[b, t] = centroid - current_emb
            else:
                # Non-confusing frame: target = 0 (no correction needed)
                residual_targets[b, t] = 0.0
    
    if not batch_mode:
        residual_targets = residual_targets.squeeze(0)  # [T, D]
    
    return residual_targets

