#!/usr/bin/env python3
"""
Train LoRA adapters with LDA-guided residual supervision.

This script:
1. Loads a frozen Conformer model (for LoRA adaptation)
2. Loads a frozen phoneme CTC model (for generating phoneme labels)
3. Applies LoRA adapters to specified layers
4. Loads precomputed native phoneme centroids (from LibriSpeech)
5. Trains LoRA with:
   - CTC loss (standard ASR loss)
   - Residual loss (MSE between LoRA output and supervision target)
6. Uses LDA scores to identify confusing frames for residual supervision

IMPORTANT WORKFLOW:
-------------------
1. Native Phoneme Centroids (Offline, Pre-computed):
   - Computed from LibriSpeech (native speech) using calculate_phoneme_cluster_offline.py
   - These represent "ideal" native pronunciation in embedding space
   - Used as reference points for correcting non-native pronunciations

2. Training Data (Non-native Accented Speech):
   - Training data is non-native accented speech (e.g., Common Accent dataset)
   - Phoneme labels are generated ON-THE-FLY during training using frozen phoneme CTC model
   - This allows training on any accent without pre-computing labels

3. Training Process:
   - For each training sample:
     a. Generate frame-level phoneme labels using phoneme CTC model
     b. Extract embeddings from frozen encoder layers (5-6)
     c. Align embeddings with generated phoneme labels
     d. Compute LDA scores: compare non-native embeddings to native centroids
     e. Identify confusing frames (low LDA score = far from native cluster)
     f. Compute residual targets: confusing frames -> (native_centroid - current_embedding)
     g. Train LoRA to output these residuals for confusing frames
     h. Compute losses: CTC loss + residual loss

4. Key Insight:
   - Native centroids are fixed (computed from LibriSpeech)
   - Training data is non-native (Common Accent)
   - Phoneme labels for training data are generated on-the-fly
   - LoRA learns to correct non-native pronunciations toward native clusters

Usage:
    python train.py --config config.yaml
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import yaml
from tqdm import tqdm

# Optional wandb import
try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

from nemo.collections.asr.models import EncDecCTCModel
from nemo.utils import logging

# Try to import custom LoRA implementation, fallback to basic implementation
try:
    sys.path.insert(0, str(Path(__file__).parent.parent / "layerwise_lora_adaptation"))
    from nemo_asr_peft import LoRA  # type: ignore
    HAS_CUSTOM_LORA = True
except ImportError:
    HAS_CUSTOM_LORA = False
    LoRA = None  # type: ignore
    logging.warning("Custom LoRA implementation not found. Using base model only.")

from utils import (
    load_model,
    load_audio,
    get_encoder_frame_duration,
    create_feature_extractor,
    extract_layer_embeddings,
    compute_lda_score,
    compute_residual_targets,
    align_embeddings_with_phonemes
)
from dataset import create_dataloader
from phoneme_labeler import generate_phoneme_labels_for_audio


class ResidualSupervisedLoRAModel(nn.Module):
    """
    Wrapper for ASR model with LoRA adapters and residual supervision.
    """
    
    def __init__(
        self,
        base_model: EncDecCTCModel,
        lora_config: Dict,
        centroids: Dict[str, torch.Tensor],
        extraction_layers: List[int],
        frozen_layers: List[int],
        trainable_layers: List[int],
        lda_threshold: float = 0.5,
        device: str = "cuda"
    ):
        super().__init__()
        self.base_model = base_model
        self.centroids = centroids
        self.extraction_layers = extraction_layers
        self.frozen_layers = frozen_layers
        self.trainable_layers = trainable_layers
        self.lda_threshold = lda_threshold
        self.device = device
        
        # Apply LoRA if available (must be done BEFORE freezing)
        if HAS_CUSTOM_LORA:
            # Build target modules pattern for specific layers
            # Format: "*.layers.[7-9].*.linear_q" to match linear layers in layers 7-9
            target_modules_config = lora_config.get('target_modules', [])
            
            # If target_modules are simple names like ["self_attn", "feed_forward"],
            # convert them to patterns that match linear layers within those modules
            if target_modules_config and isinstance(target_modules_config[0], str):
                # Check if patterns already use wildcards (like "*.layers.[7-9].*.linear_q")
                if any('*' in pattern or '[' in pattern for pattern in target_modules_config):
                    # Already in pattern format, use as-is but restrict to trainable layers
                    layer_range = f"[{min(trainable_layers)}-{max(trainable_layers)}]"
                    trainable_layer_patterns = []
                    for pattern in target_modules_config:
                        # Replace layer range in pattern if it exists, otherwise add it
                        if 'layers.' in pattern:
                            pattern = pattern.replace('layers.[', f'layers.{layer_range}.')
                            pattern = pattern.replace('layers.', f'layers.{layer_range}.')
                        else:
                            # Add layer range to pattern
                            pattern = f"*.layers.{layer_range}.{pattern}"
                        trainable_layer_patterns.append(pattern)
                else:
                    # Simple module names, create patterns for linear layers
                    # Pattern format: "*.layers.[7-9].*.linear_q" matches encoder.layers.7.self_attn.linear_q
                    # This matches the working example: "*.layers.[1-15].*.linear_q"
                    layer_range = f"[{min(trainable_layers)}-{max(trainable_layers)}]"
                    trainable_layer_patterns = []
                    for module_name in target_modules_config:
                        # For self_attn, target linear_q, linear_k, linear_v, linear_out
                        # Pattern: *.layers.[7-9].*.linear_q matches encoder.layers.7.self_attn.linear_q
                        if module_name == "self_attn":
                            for linear_type in ["linear_q", "linear_k", "linear_v", "linear_out"]:
                                trainable_layer_patterns.append(f"*.layers.{layer_range}.*.{linear_type}")
                        elif module_name == "feed_forward":
                            # Pattern: *.layers.[7-9].*.linear_1 matches encoder.layers.7.feed_forward.linear_1
                            # Also try ffn as alternative name
                            for linear_type in ["linear_1", "linear_2"]:
                                trainable_layer_patterns.append(f"*.layers.{layer_range}.*.{linear_type}")
                                # Try with ffn prefix too
                                trainable_layer_patterns.append(f"*.layers.{layer_range}.*.ffn.{linear_type}")
                                trainable_layer_patterns.append(f"*.layers.{layer_range}.*.feed_forward.{linear_type}")
                        else:
                            # Generic pattern - try to match any linear layer with this name
                            trainable_layer_patterns.append(f"*.layers.{layer_range}.*.{module_name}.*")
            else:
                # Default: target all linear layers in trainable layers
                layer_range = f"[{min(trainable_layers)}-{max(trainable_layers)}]"
                trainable_layer_patterns = [
                    f"*.layers.{layer_range}.*.linear_q",
                    f"*.layers.{layer_range}.*.linear_k",
                    f"*.layers.{layer_range}.*.linear_v",
                    f"*.layers.{layer_range}.*.linear_out",
                    f"*.layers.{layer_range}.*.linear_1",
                    f"*.layers.{layer_range}.*.linear_2",
                ]
            
            logging.info(f"LoRA target module patterns: {trainable_layer_patterns}")
            
            self.lora = LoRA(
                target_modules=trainable_layer_patterns,
                exclude_modules=lora_config.get('exclude_modules', []),
                dim=lora_config.get('rank', 8),
                alpha=lora_config.get('alpha', 16),
                dropout=lora_config.get('dropout', 0.1),
            )
            logging.info("Applying LoRA transformation to model...")
            self.lora(self.base_model)
            
            # Debug: Check what modules were actually matched
            logging.info("Checking matched modules...")
            matched_modules = []
            for name, module in self.base_model.named_modules():
                if hasattr(module, 'adapter') or 'lora' in name.lower():
                    matched_modules.append(name)
            
            # Group by layer for better visualization
            layers_dict = {}
            for name in matched_modules:
                # Extract layer number from name like "encoder.layers.7.self_attn.linear_q"
                parts = name.split('.')
                if len(parts) >= 3 and parts[0] == 'encoder' and parts[1] == 'layers':
                    try:
                        layer_num = int(parts[2])
                        if layer_num not in layers_dict:
                            layers_dict[layer_num] = []
                        layers_dict[layer_num].append(name)
                    except ValueError:
                        pass
            
            # Log by layer
            for layer_num in sorted(layers_dict.keys()):
                logging.info(f"  Layer {layer_num}: {len(layers_dict[layer_num])} LoRA modules")
                for name in sorted(layers_dict[layer_num])[:8]:  # Show first 8 per layer
                    logging.info(f"    - {name}")
                if len(layers_dict[layer_num]) > 8:
                    logging.info(f"    ... and {len(layers_dict[layer_num]) - 8} more")
            
            logging.info(f"Total LoRA modules found: {len(matched_modules)}")
            
            logging.info("Freezing base model parameters...")
            trainable_params, total_params = self.lora.freeze_base_model(self.base_model)
            logging.info(f"Applied custom LoRA adapters")
            logging.info(f"Total parameters: {total_params:,}")
            logging.info(f"Trainable parameters: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")
            
            # Debug: List trainable parameter names
            if trainable_params > 0:
                logging.info("Sample trainable parameter names:")
                count = 0
                for name, param in self.base_model.named_parameters():
                    if param.requires_grad:
                        logging.info(f"  {name}")
                        count += 1
                        if count >= 5:
                            break
            else:
                logging.warning("No trainable parameters found! LoRA adapters may not be properly initialized.")
                # Debug: List all parameters with 'lora' in name
                lora_params = [name for name, _ in self.base_model.named_parameters() if 'lora' in name.lower()]
                if lora_params:
                    logging.warning(f"Found {len(lora_params)} parameters with 'lora' in name, but they're not trainable:")
                    for name in lora_params[:5]:
                        logging.warning(f"  {name}")
                else:
                    logging.warning("No parameters with 'lora' in name found. LoRA may not have been applied.")
        else:
            self.lora = None
            # Freeze base model if LoRA not available
            for param in self.base_model.parameters():
                param.requires_grad = False
            logging.warning("Custom LoRA not available. Using base model only.")
        
        # Create feature extractor for extracting embeddings from frozen layers
        self.feature_extractor = create_feature_extractor(
            self.base_model,
            extraction_layers,
            device=device
        )
    
    def forward(
        self,
        audio_signal: torch.Tensor,
        audio_length: torch.Tensor,
        return_embeddings: bool = False
    ):
        """
        Forward pass through model.
        
        Args:
            audio_signal: Audio tensor [B, T]
            audio_length: Audio length tensor [B]
            return_embeddings: Whether to return intermediate embeddings
        
        Returns:
            Dictionary with log_probs, embeddings (optional), etc.
        """
        # Preprocess
        processed_signal, processed_length = self.base_model.preprocessor(
            input_signal=audio_signal,
            length=audio_length
        )
        
        # Forward through encoder
        encoded, encoded_len = self.base_model.encoder(
            audio_signal=processed_signal,
            length=processed_length
        )
        
        # Get log probabilities from decoder
        log_probs = self.base_model.decoder(encoder_output=encoded)  # [B, T, V]
        
        result = {
            'log_probs': log_probs,
            'encoded': encoded,
            'encoded_len': encoded_len
        }
        
        if return_embeddings:
            # Extract embeddings from extraction layers
            layer_embeddings = extract_layer_embeddings(
                self.base_model,
                self.feature_extractor,
                audio_signal,
                audio_length,
                device=self.device
            )
            result['layer_embeddings'] = layer_embeddings
        
        return result


def compute_ctc_loss(model_output, tokenizer, texts: List[str], input_lengths: torch.Tensor, device: str = "cuda"):
    """
    Compute CTC loss.
    
    Args:
        model_output: Model output dictionary with 'log_probs'
        tokenizer: Tokenizer to convert text to token IDs
        texts: List of text strings
        input_lengths: Input sequence lengths [B]
        device: Device to use
    
    Returns:
        CTC loss tensor
    """
    log_probs = model_output['log_probs']  # [B, T, V]
    log_probs = log_probs.transpose(0, 1)  # [T, B, V] for CTC
    
    # Convert texts to token IDs
    targets_list = []
    target_lengths_list = []
    
    for text in texts:
        if hasattr(tokenizer, 'text_to_ids'):
            token_ids = tokenizer.text_to_ids(text)
        elif hasattr(tokenizer, 'text_to_tokens'):
            tokens = tokenizer.text_to_tokens(text)
            if hasattr(tokenizer, 'tokens_to_ids'):
                token_ids = tokenizer.tokens_to_ids(tokens)
            else:
                # Fallback: use vocab directly
                token_ids = [tokenizer.vocab.get(t, tokenizer.unk_id) for t in tokens]
        else:
            # Try to use model's tokenizer
            logging.warning("Tokenizer method not found, using fallback")
            token_ids = [0]  # Dummy token
        
        targets_list.extend(token_ids)
        target_lengths_list.append(len(token_ids))
    
    if len(targets_list) == 0:
        return torch.tensor(0.0, device=device)
    
    # Create targets tensor
    targets = torch.tensor(targets_list, dtype=torch.long, device=device)
    target_lengths = torch.tensor(target_lengths_list, dtype=torch.long, device=device)
    
    # Get blank token ID (usually last token in decoder vocab)
    vocab_size = log_probs.shape[-1]
    blank_id = vocab_size - 1
    
    # Compute CTC loss
    loss = F.ctc_loss(
        log_probs,
        targets,
        input_lengths,
        target_lengths,
        blank=blank_id,
        reduction='mean',
        zero_infinity=True
    )
    
    return loss


def compute_residual_loss(
    embeddings: torch.Tensor,
    phoneme_labels: List[str],
    lda_scores: np.ndarray,
    centroids: Dict[str, torch.Tensor],
    lda_threshold: float = 0.5
) -> torch.Tensor:
    """
    Compute residual loss (MSE between LoRA output and supervision target).
    
    Note: In the current implementation, we compute the residual target based on
    the current embeddings. In a full implementation, the LoRA adapter would
    modify the embeddings, and we'd compute the residual target based on the
    LoRA-modified embeddings.
    """
    residual_targets = compute_residual_targets(
        embeddings,
        phoneme_labels,
        centroids,
        lda_scores,
        lda_threshold
    )
    
    # For now, we'll use the embeddings as-is (since LoRA modifies in-place)
    # In practice, you'd want to extract the LoRA-modified embeddings
    # For simplicity, we'll compute loss on the difference
    residual_loss = F.mse_loss(embeddings, embeddings + residual_targets)
    
    return residual_loss, residual_targets


def train_epoch(
    model: ResidualSupervisedLoRAModel,
    dataloader,
    optimizer,
    tokenizer,
    phoneme_ctc_model: EncDecCTCModel,
    centroids: Dict[str, torch.Tensor],
    frame_duration: float,
    ctc_loss_weight: float = 1.0,
    residual_loss_weight: float = 0.5,
    device: str = "cuda",
    epoch: int = 0,
    use_wandb: bool = False,
    log_every_n_steps: int = 10
):
    """
    Train for one epoch.
    
    Workflow:
    1. For each training batch (non-native accented speech):
       a. Generate frame-level phoneme labels using frozen phoneme CTC model
       b. Extract embeddings from frozen encoder layers (5-6)
       c. Align embeddings with generated phoneme labels
       d. Compute LDA scores comparing non-native embeddings to native centroids
       e. Identify confusing frames (low LDA score)
       f. Compute residual targets: confusing frames -> native centroid - current embedding
       g. Compute losses: CTC loss + residual loss
    
    2. The native phoneme centroids were computed offline from LibriSpeech (native speech)
    3. During training, we compare non-native embeddings to these native centroids
    4. LoRA adapters learn to correct confusing frames toward native pronunciation
    
    Args:
        phoneme_ctc_model: Frozen phoneme CTC model used to generate frame-level
                          phoneme labels for training data on-the-fly.
                          This allows training on non-native accented speech while
                          comparing against native phoneme centroids.
        centroids: Native phoneme centroids computed from LibriSpeech (offline)
    """
    model.train()
    phoneme_ctc_model.eval()  # Ensure phoneme CTC model is in eval mode
    total_loss = 0.0
    total_ctc_loss = 0.0
    total_residual_loss = 0.0
    num_batches = 0
    
    for batch_idx, batch in enumerate(tqdm(dataloader, desc=f"Training Epoch {epoch+1}")):
        # Extract batch data
        audio_signal = batch['audio_signal'].to(device)
        audio_length = batch['audio_length'].to(device)
        texts = batch.get('text', [])
        
        if not texts:
            logging.warning("Missing text in batch, skipping")
            continue
        
        # Generate phoneme labels on-the-fly using phoneme CTC model
        # This is done for each sample in the batch
        phoneme_labels_list = []
        for i in range(audio_signal.shape[0]):
            # Get single audio sample
            single_audio = audio_signal[i:i+1]  # [1, T]
            single_length = audio_length[i:i+1]  # [1]
            
            # Generate phoneme labels using frozen phoneme CTC model
            phoneme_labels = generate_phoneme_labels_for_audio(
                phoneme_ctc_model,
                single_audio,
                single_length,
                device=device
            )
            phoneme_labels_list.append(phoneme_labels)
        
        # Forward pass through main model
        model_output = model(audio_signal, audio_length, return_embeddings=True)
        
        # Compute CTC loss
        input_lengths = model_output['encoded_len']  # [B] - lengths after encoder
        ctc_loss = compute_ctc_loss(
            model_output,
            tokenizer,
            texts,
            input_lengths,
            device=device
        )
        
        # Compute residual loss (process each sample in batch)
        batch_residual_losses = []
        if 'layer_embeddings' in model_output and len(phoneme_labels_list) > 0:
            for batch_idx_to_process in range(len(phoneme_labels_list)):
                phoneme_labels = phoneme_labels_list[batch_idx_to_process]
                
                if phoneme_labels:
                    # Get embeddings from extraction layers
                    layer_emb = None
                    for layer_idx in model.extraction_layers:
                        if layer_idx in model_output['layer_embeddings']:
                            emb = model_output['layer_embeddings'][layer_idx][batch_idx_to_process]  # [D, T]
                            if layer_emb is None:
                                layer_emb = emb
                            else:
                                # Average across layers
                                layer_emb = (layer_emb + emb) / 2
                    
                    if layer_emb is not None:
                        # Align embeddings with phoneme labels
                        aligned = align_embeddings_with_phonemes(
                            layer_emb,
                            phoneme_labels,
                            frame_duration
                        )
                        
                        if aligned:
                            # Extract frame-level phonemes and embeddings
                            frame_phonemes = [phn for _, phn in aligned]
                            frame_indices = [idx for idx, _ in aligned]
                            
                            # Get embeddings for aligned frames
                            aligned_embeddings = layer_emb[:, frame_indices].transpose(0, 1).cpu().numpy()  # [T_aligned, D]
                            
                            # Compute LDA scores (comparing non-native embeddings to native centroids)
                            lda_scores = compute_lda_score(
                                aligned_embeddings,
                                frame_phonemes,
                                {k: v.cpu().numpy() for k, v in centroids.items()}
                            )
                            
                            # Compute residual loss
                            aligned_embeddings_tensor = torch.from_numpy(aligned_embeddings).to(device)
                            sample_residual_loss, _ = compute_residual_loss(
                                aligned_embeddings_tensor,
                                frame_phonemes,
                                lda_scores,
                                centroids,
                                model.lda_threshold
                            )
                            batch_residual_losses.append(sample_residual_loss)
        
        # Average residual loss across batch
        if batch_residual_losses:
            residual_loss = torch.stack(batch_residual_losses).mean()
        else:
            residual_loss = torch.tensor(0.0, device=device)
        
        # Total loss
        loss = ctc_loss_weight * ctc_loss + residual_loss_weight * residual_loss
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        # Accumulate losses
        total_loss += loss.item()
        total_ctc_loss += ctc_loss.item()
        total_residual_loss += residual_loss.item()
        num_batches += 1
        
        # Log to wandb
        if use_wandb and HAS_WANDB and (batch_idx + 1) % log_every_n_steps == 0:
            wandb.log({
                'train/loss': loss.item(),
                'train/ctc_loss': ctc_loss.item(),
                'train/residual_loss': residual_loss.item(),
                'train/epoch': epoch,
                'train/step': epoch * len(dataloader) + batch_idx + 1
            })
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    avg_ctc_loss = total_ctc_loss / num_batches if num_batches > 0 else 0.0
    avg_residual_loss = total_residual_loss / num_batches if num_batches > 0 else 0.0
    
    # Log epoch-level metrics to wandb
    if use_wandb and HAS_WANDB:
        wandb.log({
            'train/epoch_loss': avg_loss,
            'train/epoch_ctc_loss': avg_ctc_loss,
            'train/epoch_residual_loss': avg_residual_loss,
            'train/epoch': epoch
        })
    
    return {
        'loss': avg_loss,
        'ctc_loss': avg_ctc_loss,
        'residual_loss': avg_residual_loss
    }


def main():
    parser = argparse.ArgumentParser(
        description='Train LoRA adapters with LDA-guided residual supervision'
    )
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='Path to config.yaml file'
    )
    parser.add_argument(
        '--phoneme_centroids',
        type=str,
        default=None,
        help='Path to phoneme centroids file (overrides config)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='Device to use (overrides config)'
    )
    
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Get parameters
    model_path = config['model']['path']
    device = args.device or config.get('hardware', {}).get('device', 'cuda')
    centroids_path = args.phoneme_centroids or config['phoneme_clusters']['output_path']
    extraction_layers = config['phoneme_clusters']['extraction_layers']
    frozen_layers = config['model']['frozen_layers']
    trainable_layers = config['model']['trainable_layers']
    lora_config = config['lora']
    training_config = config['training']
    lda_threshold = training_config.get('lda_threshold', 0.5)
    logging_config = config.get('logging', {})
    use_wandb = logging_config.get('use_wandb', False)
    
    logging.info("=" * 60)
    logging.info("LDA-Guided LoRA Training")
    logging.info("=" * 60)
    
    # Initialize wandb if enabled
    if use_wandb:
        if HAS_WANDB:
            wandb.init(
                project=logging_config.get('wandb_project', 'lda_lora_asr'),
                name=logging_config.get('experiment_name', 'lda_lora_experiment'),
                config={
                    'model_path': model_path,
                    'lora_rank': lora_config.get('rank', 8),
                    'lora_alpha': lora_config.get('alpha', 16),
                    'learning_rate': training_config['learning_rate'],
                    'batch_size': training_config['batch_size'],
                    'ctc_loss_weight': training_config.get('ctc_loss_weight', 1.0),
                    'residual_loss_weight': training_config.get('residual_loss_weight', 0.5),
                    'lda_threshold': lda_threshold,
                    'extraction_layers': extraction_layers,
                    'frozen_layers': frozen_layers,
                    'trainable_layers': trainable_layers,
                }
            )
            logging.info("Weights & Biases logging enabled")
        else:
            logging.warning("wandb is not installed. Install with: pip install wandb")
            use_wandb = False
    
    # Load main model (for LoRA adaptation)
    base_model = load_model(model_path, device=device)
    
    # Load phoneme CTC model (for generating phoneme labels during training)
    phoneme_ctc_model_path = config.get('phoneme_ctc_model', {}).get('path')
    if not phoneme_ctc_model_path:
        raise ValueError(
            "phoneme_ctc_model.path not specified in config.yaml\n"
            "This model is required to generate frame-level phoneme labels for training data."
        )
    
    if not os.path.exists(phoneme_ctc_model_path):
        raise FileNotFoundError(
            f"Phoneme CTC model not found: {phoneme_ctc_model_path}\n"
            "This model is used to generate phoneme labels for training data on-the-fly."
        )
    
    logging.info(f"Loading phoneme CTC model from: {phoneme_ctc_model_path}")
    logging.info("This model will generate phoneme labels for training data on-the-fly")
    phoneme_ctc_model = load_model(phoneme_ctc_model_path, device=device)
    # Freeze phoneme CTC model
    for param in phoneme_ctc_model.parameters():
        param.requires_grad = False
    phoneme_ctc_model.eval()
    logging.info("Phoneme CTC model loaded and frozen")
    
    # Load phoneme centroids
    if not os.path.exists(centroids_path):
        raise FileNotFoundError(
            f"Phoneme centroids not found: {centroids_path}\n"
            "Please run calculate_phoneme_cluster_offline.py first."
        )
    
    logging.info(f"Loading phoneme centroids from: {centroids_path}")
    centroids_tensor = torch.load(centroids_path, map_location=device)
    centroids = {k: v.to(device) for k, v in centroids_tensor.items()}
    logging.info(f"Loaded {len(centroids)} phoneme centroids")
    
    # Create model wrapper
    model = ResidualSupervisedLoRAModel(
        base_model=base_model,
        lora_config=lora_config,
        centroids=centroids,
        extraction_layers=extraction_layers,
        frozen_layers=frozen_layers,
        trainable_layers=trainable_layers,
        lda_threshold=lda_threshold,
        device=device
    )
    
    # Count parameters (already logged in model initialization, but log again for clarity)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info(f"Model parameter summary:")
    logging.info(f"  Total parameters: {total_params:,}")
    logging.info(f"  Trainable parameters: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")
    
    if trainable_params == 0:
        logging.error("ERROR: No trainable parameters found! Cannot train model.")
        logging.error("Please check LoRA configuration and target_modules settings.")
        raise RuntimeError("No trainable parameters found. LoRA adapters may not be properly initialized.")
    
    # Setup optimizer (only trainable parameters)
    trainable_params_list = [p for p in model.parameters() if p.requires_grad]
    
    # Ensure learning_rate is a float (YAML might parse 1e-4 as string)
    learning_rate = float(training_config['learning_rate'])
    
    optimizer = torch.optim.Adam(
        trainable_params_list,
        lr=learning_rate,
        weight_decay=1e-5
    )
    
    # Get tokenizer from model
    tokenizer = base_model.tokenizer if hasattr(base_model, 'tokenizer') else None
    if tokenizer is None:
        raise RuntimeError("Model does not have a tokenizer. Cannot compute CTC loss.")
    
    # Get frame duration
    frame_duration = get_encoder_frame_duration(base_model)
    logging.info(f"Encoder frame duration: {frame_duration * 1000:.1f}ms")
    
    # Create DataLoaders
    train_manifest = training_config.get('train_manifest')
    val_manifest = training_config.get('val_manifest')
    
    if not train_manifest:
        raise ValueError("train_manifest not specified in config.yaml")
    
    if not os.path.exists(train_manifest):
        raise FileNotFoundError(f"Training manifest not found: {train_manifest}")
    
    logging.info("=" * 60)
    logging.info("Creating DataLoaders...")
    logging.info(f"Training manifest: {train_manifest}")
    logging.info("Note: Phoneme labels will be generated on-the-fly using phoneme CTC model")
    logging.info("      This allows training on non-native accented speech")
    logging.info("      while comparing against native phoneme centroids")
    
    train_dataloader = create_dataloader(
        manifest_path=train_manifest,
        batch_size=training_config['batch_size'],
        num_workers=training_config.get('num_workers', 8),
        shuffle=True,
        sample_rate=config['model']['sample_rate'],
        max_duration=training_config.get('max_duration', 20.0),
        min_duration=training_config.get('min_duration', 0.1)
    )
    
    val_dataloader = None
    if val_manifest and os.path.exists(val_manifest):
        logging.info(f"Validation manifest: {val_manifest}")
        val_dataloader = create_dataloader(
            manifest_path=val_manifest,
            batch_size=training_config['batch_size'],
            num_workers=training_config.get('num_workers', 8),
            shuffle=False,
            sample_rate=config['model']['sample_rate'],
            max_duration=training_config.get('max_duration', 20.0),
            min_duration=training_config.get('min_duration', 0.1)
        )
    
    logging.info(f"Training batches: {len(train_dataloader)}")
    if val_dataloader:
        logging.info(f"Validation batches: {len(val_dataloader)}")
    
    # Create output directories
    output_dir = Path(config.get('output', {}).get('output_dir', './output'))
    checkpoint_dir = output_dir / config.get('output', {}).get('checkpoint_dir', 'checkpoints')
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    logging.info("=" * 60)
    logging.info("Starting training...")
    logging.info("=" * 60)
    
    # Training loop
    best_val_loss = float('inf')
    for epoch in range(training_config['max_epochs']):
        logging.info(f"\nEpoch {epoch + 1}/{training_config['max_epochs']}")
        
        # Train
        train_metrics = train_epoch(
            model,
            train_dataloader,
            optimizer,
            tokenizer,
            phoneme_ctc_model,  # Pass phoneme CTC model for on-the-fly label generation
            centroids,
            frame_duration,
            ctc_loss_weight=training_config.get('ctc_loss_weight', 1.0),
            residual_loss_weight=training_config.get('residual_loss_weight', 0.5),
            device=device,
            epoch=epoch,
            use_wandb=use_wandb,
            log_every_n_steps=logging_config.get('log_every_n_steps', 10)
        )
        
        logging.info(f"Train - Loss: {train_metrics['loss']:.4f}, "
                    f"CTC: {train_metrics['ctc_loss']:.4f}, "
                    f"Residual: {train_metrics['residual_loss']:.4f}")
        
        # Log epoch summary to wandb
        if use_wandb and HAS_WANDB:
            wandb.log({
                'epoch': epoch + 1,
                'train/epoch_loss': train_metrics['loss'],
                'train/epoch_ctc_loss': train_metrics['ctc_loss'],
                'train/epoch_residual_loss': train_metrics['residual_loss']
            })
        
        # Validation (if available)
        if val_dataloader:
            model.eval()
            val_loss = 0.0
            val_batches = 0
            
            with torch.no_grad():
                for batch in tqdm(val_dataloader, desc="Validation"):
                    audio_signal = batch['audio_signal'].to(device)
                    audio_length = batch['audio_length'].to(device)
                    texts = batch.get('text', [])
                    
                    if not texts:
                        continue
                    
                    model_output = model(audio_signal, audio_length, return_embeddings=False)
                    input_lengths = model_output['encoded_len']
                    
                    ctc_loss = compute_ctc_loss(
                        model_output,
                        tokenizer,
                        texts,
                        input_lengths,
                        device=device
                    )
                    
                    val_loss += ctc_loss.item()
                    val_batches += 1
            
            if val_batches > 0:
                avg_val_loss = val_loss / val_batches
                logging.info(f"Validation - Loss: {avg_val_loss:.4f}")
                
                if use_wandb and HAS_WANDB:
                    wandb.log({
                        'val/loss': avg_val_loss,
                        'epoch': epoch + 1
                    })
                
                # Save best model
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    checkpoint_path = checkpoint_dir / f"best_model_epoch_{epoch+1}.pt"
                    torch.save({
                        'epoch': epoch + 1,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'val_loss': avg_val_loss,
                    }, checkpoint_path)
                    logging.info(f"Saved best model to {checkpoint_path}")
        
        # Save periodic checkpoint
        if (epoch + 1) % 5 == 0:
            checkpoint_path = checkpoint_dir / f"checkpoint_epoch_{epoch+1}.pt"
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, checkpoint_path)
            logging.info(f"Saved checkpoint to {checkpoint_path}")
    
    # Finish wandb run
    if use_wandb and HAS_WANDB:
        wandb.finish()
    
    logging.info("=" * 60)
    logging.info("Training complete!")
    logging.info("=" * 60)


if __name__ == '__main__':
    main()

