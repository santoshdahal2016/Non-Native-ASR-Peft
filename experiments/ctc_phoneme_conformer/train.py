#!/usr/bin/env python3
"""
Train a Phoneme CTC Model based on Conformer CTC.

This script expects preprocessed manifests (created by process_manifests.py):
1. Loads preprocessed phoneme manifests from output directory
2. Loads or creates phoneme tokenizer
3. Trains a Conformer CTC model on phoneme sequences

Usage:
    # First, preprocess manifests:
    python process_manifests.py \
        --train_manifest /path/to/train.json \
        --val_manifest /path/to/val.json \
        --output_dir ./processed_data
    
    # Then, train:
    python train.py --output_dir ./processed_data
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Dict, Set
from collections import Counter
import tempfile

import lightning.pytorch as pl
from omegaconf import OmegaConf, DictConfig
import torch

from nemo.collections.asr.models import EncDecCTCModel
from nemo.collections.common.tokenizers.char_tokenizer import CharTokenizer
from nemo.utils import logging
from nemo.utils.exp_manager import exp_manager
from nemo.utils.trainer_utils import resolve_trainer_cfg

# Import phoneme processing utilities
from phoneme_processing import (
    load_manifest,
    PhonemeTokenizer,
    create_phoneme_tokenizer
)


def create_fresh_model(
    vocab_size: int,
    tokenizer: PhonemeTokenizer,
    sample_rate: int = 16000
) -> EncDecCTCModel:
    """
    Create a fresh Conformer CTC model from scratch for phoneme tokenization.

    Args:
        vocab_size: Vocabulary size (number of phonemes)
        tokenizer: Phoneme tokenizer instance
        sample_rate: Audio sample rate

    Returns:
        Fresh EncDecCTCModel instance
    """
    logging.info("Creating fresh Conformer CTC model for phoneme tokenization...")

    # Create model configuration for a small Conformer CTC model
    # Use simple string labels in order
    labels = []
    for i in range(vocab_size):
        # Find the token that has ID i
        for token, token_id in tokenizer.vocab.items():
            if token_id == i:
                labels.append(token)
                break

    model_cfg = OmegaConf.create({
        'sample_rate': sample_rate,
        'labels': labels,
        'preprocessor': {
            '_target_': 'nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor',
            'sample_rate': sample_rate,
            'normalize': "per_feature",
            'window_size': 0.025,
            'window_stride': 0.01,
            'window': "hann",
            'features': 80,
            'n_fft': 512,
            'log': True,
            'frame_splicing': 1,
            'dither': 1e-5,
            'pad_to': 0,
            'pad_value': 0.0,
        },
        'encoder': {
            '_target_': 'nemo.collections.asr.modules.ConformerEncoder',
            'feat_in': 80,
            'feat_out': -1,
            'n_layers': 16,
            'd_model': 176,
            'subsampling': 'striding',
            'subsampling_factor': 4,
            'subsampling_conv_channels': 176,
            'ff_expansion_factor': 4,
            'self_attention_model': 'rel_pos',
            'n_heads': 4,
            'att_context_size': [-1, -1],
            'xscaling': True,
            'untie_biases': True,
            'pos_emb_max_len': 5000,
            'conv_kernel_size': 31,
            'dropout': 0.1,
            'dropout_emb': 0.0,
            'dropout_att': 0.1,
        },
        'decoder': {
            '_target_': 'nemo.collections.asr.modules.ConvASRDecoder',
            'feat_in': 176,
            'num_classes': vocab_size,
            'vocabulary': list(tokenizer.vocab.keys()),
        },
    })

    # Create the model
    model = EncDecCTCModel(cfg=model_cfg)

    # Set the tokenizer
    model.tokenizer = tokenizer
    model._tokenizer = tokenizer

    logging.info(f"Created fresh model with {vocab_size} phoneme classes")
    logging.info(f"Model architecture: {model.cfg.encoder.n_layers} layers, {model.cfg.encoder.d_model} hidden dim")

    return model


def main():
    parser = argparse.ArgumentParser(
        description='Train Phoneme CTC Model based on Conformer CTC'
    )
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to YAML configuration file (optional)'
    )
    parser.add_argument(
        '--train_manifest',
        type=str,
        default=None,
        help='[OPTIONAL] Original training manifest path (for config compatibility). Training uses preprocessed manifest from output_dir.'
    )
    parser.add_argument(
        '--val_manifest',
        type=str,
        default=None,
        help='[OPTIONAL] Original validation manifest path (for config compatibility). Training uses preprocessed manifest from output_dir.'
    )
    parser.add_argument(
        '--test_manifest',
        type=str,
        default=None,
        help='[OPTIONAL] Original test manifest path (for config compatibility). Training uses preprocessed manifest from output_dir if available.'
    )
    parser.add_argument(
        '--manifest',
        type=str,
        default=None,
        help='[DEPRECATED] Path to input manifest file. Use --train_manifest, --val_manifest instead.'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='./phoneme_ctc_output',
        help='Output directory for model and logs'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=16,
        help='Batch size for training'
    )
    parser.add_argument(
        '--learning_rate',
        type=float,
        default=1e-3,
        help='Learning rate'
    )
    parser.add_argument(
        '--max_epochs',
        type=int,
        default=50,
        help='Maximum number of training epochs'
    )
    parser.add_argument(
        '--sample_rate',
        type=int,
        default=16000,
        help='Audio sample rate'
    )
    parser.add_argument(
        '--num_workers',
        type=int,
        default=8,
        help='Number of data loader workers'
    )
    parser.add_argument(
        '--devices',
        type=int,
        default=1,
        help='Number of GPUs to use (-1 for all available)'
    )
    parser.add_argument(
        '--precision',
        type=str,
        default='32',
        help='Training precision: 16, 32, or bf16'
    )
    parser.add_argument(
        '--val_split',
        type=float,
        default=0.1,
        help='Validation split ratio (0.0 to 1.0)'
    )
    parser.add_argument(
        '--tokenizer_dir',
        type=str,
        default=None,
        help='Directory to save tokenizer vocabulary'
    )
    parser.add_argument(
        '--ckpt_path',
        type=str,
        default=None,
        help='Path to checkpoint file (.ckpt) or .nemo model to resume training from'
    )
    
    args = parser.parse_args()
    
    # Determine config file path
    config_path = args.config
    if not config_path:
        # Check for default config.yaml in current directory
        default_config = 'config.yaml'
        if os.path.exists(default_config):
            config_path = default_config
            logging.info(f"Using default config file: {default_config}")
    
    # Load config if found
    if config_path and os.path.exists(config_path):
        cfg = OmegaConf.load(config_path)
        logging.info(f"Loaded config from: {config_path}")
        # Override with command line arguments (CLI takes precedence)
        if args.train_manifest:
            cfg.train_manifest = args.train_manifest
        if args.val_manifest:
            cfg.val_manifest = args.val_manifest
        if args.test_manifest:
            cfg.test_manifest = args.test_manifest
        if args.manifest:  # Legacy support
            cfg.manifest = args.manifest
        # Merge config values into args namespace
        for key, value in cfg.items():
            if not hasattr(args, key) or getattr(args, key) is None:
                setattr(args, key, value)
        # Handle nested configs
        if hasattr(cfg, 'training'):
            for key, value in cfg.training.items():
                if not hasattr(args, key) or getattr(args, key) is None:
                    setattr(args, key, value)
        if hasattr(cfg, 'hardware'):
            for key, value in cfg.hardware.items():
                if not hasattr(args, key) or getattr(args, key) is None:
                    setattr(args, key, value)
    elif config_path:
        logging.warning(f"Config file not found: {config_path}, using command line arguments only")
    
    # Note: We no longer validate original manifest files since we use preprocessed manifests
    # The preprocessed manifests will be validated when loading
    # Original manifest arguments are kept for config file compatibility only
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load preprocessed manifests (expected to be created by process_manifests.py)
    train_processed_path = os.path.join(args.output_dir, 'train_phoneme_manifest.json')
    val_processed_path = os.path.join(args.output_dir, 'val_phoneme_manifest.json')
    test_processed_path = os.path.join(args.output_dir, 'test_phoneme_manifest.json')
    
    # Validate that preprocessed manifests exist
    if not os.path.exists(train_processed_path):
        raise FileNotFoundError(
            f"Preprocessed training manifest not found: {train_processed_path}\n"
            f"Please run process_manifests.py first to preprocess the manifests."
        )
    if not os.path.exists(val_processed_path):
        raise FileNotFoundError(
            f"Preprocessed validation manifest not found: {val_processed_path}\n"
            f"Please run process_manifests.py first to preprocess the manifests."
        )
    
    logging.info(f"Loading preprocessed training manifest: {train_processed_path}")
    logging.info(f"Loading preprocessed validation manifest: {val_processed_path}")
    
    # Extract phonemes from preprocessed manifests
    train_phonemes = set()
    for entry in load_manifest(train_processed_path):
        text = entry.get('text', '')
        if text:
            train_phonemes.update(text.split())
    
    val_phonemes = set()
    for entry in load_manifest(val_processed_path):
        text = entry.get('text', '')
        if text:
            val_phonemes.update(text.split())
    
    # Load test manifest if it exists
    test_phonemes = set()
    if os.path.exists(test_processed_path):
        logging.info(f"Loading preprocessed test manifest: {test_processed_path}")
        for entry in load_manifest(test_processed_path):
            text = entry.get('text', '')
            if text:
                test_phonemes.update(text.split())
    else:
        test_processed_path = None
        logging.info("No preprocessed test manifest found, skipping test set")
    
    # Collect all unique phonemes from all manifests for tokenizer
    all_phonemes = train_phonemes | val_phonemes | test_phonemes
    logging.info(f"Found {len(all_phonemes)} unique phonemes across all datasets")
    
    # Load or create tokenizer
    tokenizer_dir = args.tokenizer_dir or os.path.join(args.output_dir, 'tokenizer')
    vocab_path = os.path.join(tokenizer_dir, 'vocab.txt')
    
    if os.path.exists(vocab_path):
        logging.info(f"Loading existing tokenizer from: {tokenizer_dir}")
        # Load phonemes from vocab file
        loaded_phonemes = set()
        with open(vocab_path, 'r', encoding='utf-8') as f:
            for line in f:
                phoneme = line.strip()
                if phoneme:
                    loaded_phonemes.add(phoneme)
        
        # Verify that loaded phonemes match what we found in manifests
        if loaded_phonemes != all_phonemes:
            logging.warning(
                f"Tokenizer vocabulary mismatch!\n"
                f"  Found in manifests: {len(all_phonemes)} phonemes\n"
                f"  In tokenizer vocab: {len(loaded_phonemes)} phonemes\n"
                f"  Using tokenizer vocabulary (may cause issues if phonemes are missing)"
            )
            all_phonemes = loaded_phonemes
        
        tokenizer = create_phoneme_tokenizer(all_phonemes, tokenizer_dir)
    else:
        logging.info(f"Creating new tokenizer in: {tokenizer_dir}")
        tokenizer = create_phoneme_tokenizer(all_phonemes, tokenizer_dir)
    
    vocab_size = tokenizer.vocab_size  # This includes special tokens
    
    # Use preprocessed manifests directly
    train_manifest_path = train_processed_path
    val_manifest_path = val_processed_path
    
    # Load model from checkpoint or create fresh
    if args.ckpt_path:
        if not os.path.exists(args.ckpt_path):
            raise FileNotFoundError(f"Checkpoint file not found: {args.ckpt_path}")
        
        if args.ckpt_path.endswith('.nemo'):
            # Load from .nemo file
            logging.info(f"Loading model from .nemo file: {args.ckpt_path}")
            from nemo.collections.asr.models import EncDecCTCModel
            model = EncDecCTCModel.restore_from(restore_path=args.ckpt_path)
            logging.info("Model loaded from .nemo file. Note: Make sure tokenizer matches!")
            # Update tokenizer if needed (model might have its own tokenizer)
            if hasattr(model, 'tokenizer') and model.tokenizer is not None:
                logging.info("Using tokenizer from loaded model")
                tokenizer = model.tokenizer
                vocab_size = tokenizer.vocab_size
        else:
            # For .ckpt files, we'll create the model first and pass checkpoint to trainer
            logging.info(f"Will resume training from checkpoint: {args.ckpt_path}")
            model = create_fresh_model(
                vocab_size=vocab_size,
                tokenizer=tokenizer,
                sample_rate=args.sample_rate
            )
    else:
        # Create fresh model from scratch
        model = create_fresh_model(
            vocab_size=vocab_size,
            tokenizer=tokenizer,
            sample_rate=args.sample_rate
        )
    
    # Setup training data
    # Configure dataset to use our phoneme tokenizer
    # The labels list tells NeMo what tokens to expect
    labels_list = []
    for i in range(vocab_size):
        # Find the token that has ID i
        for token, token_id in tokenizer.vocab.items():
            if token_id == i:
                labels_list.append(token)
                break
    
    train_ds_config = {
        'manifest_filepath': train_manifest_path,
        'sample_rate': args.sample_rate,
        'batch_size': args.batch_size,
        'shuffle': True,
        'num_workers': args.num_workers,
        'pin_memory': True,
        'max_duration': 20.0,
        'min_duration': 0.1,
        'labels': labels_list,  # Use our custom tokenizer labels in correct order
        'use_start_end_token': False,  # Don't add start/end tokens for CTC
    }
    
    val_ds_config = {
        'manifest_filepath': val_manifest_path,
        'sample_rate': args.sample_rate,
        'batch_size': args.batch_size,
        'shuffle': False,
        'num_workers': args.num_workers,
        'pin_memory': True,
        'labels': labels_list,  # Use our custom tokenizer labels in correct order
        'use_start_end_token': False,  # Don't add start/end tokens for CTC
    }
    
    model.setup_training_data(train_data_config=train_ds_config)
    model.setup_validation_data(val_data_config=val_ds_config)
    
    # Create a callback to log sample predictions and references (without WER)
    class SampleLoggingCallback(pl.Callback):
        """Callback to log sample predictions and references."""
        
        def __init__(self):
            super().__init__()
            self.first_val_batch = None  # Store first validation batch for sample logging
        
        def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
            """Store first validation batch for sample logging."""
            # Store first batch of validation for logging at epoch end
            if batch_idx == 0 and dataloader_idx == 0:
                self.first_val_batch = batch
        
        def on_validation_epoch_start(self, trainer, pl_module):
            """Reset stored batch at start of validation."""
            self.first_val_batch = None
        
        def on_validation_epoch_end(self, trainer, pl_module):
            """Log sample predictions and references at end of validation epoch."""
            # Log sample predictions from stored validation batch
            if self.first_val_batch is not None:
                try:
                    batch = self.first_val_batch
                    if isinstance(batch, (list, tuple)) and len(batch) >= 3:
                        # Get audio signal and transcript
                        audio_signal = batch[0]
                        audio_signal_length = batch[1]
                        transcript = batch[2]
                        transcript_length = batch[3] if len(batch) > 3 else None
                        
                        pl_module.eval()
                        with torch.no_grad():
                            # Get predictions for first sample only
                            try:
                                # Process first sample in batch
                                first_audio = audio_signal[0:1]  # Keep batch dimension [1, T]
                                first_audio_len = audio_signal_length[0:1]  # Keep batch dimension [1]
                                
                                # Preprocess audio first
                                processed_signal, processed_length = pl_module.preprocessor(
                                    input_signal=first_audio,
                                    length=first_audio_len
                                )
                                
                                # Forward pass through encoder
                                encoded, encoded_len = pl_module.encoder(
                                    audio_signal=processed_signal,
                                    length=processed_length
                                )
                                
                                # Get log probabilities from decoder
                                log_probs = pl_module.decoder(encoder_output=encoded)
                                
                                # Get predictions (argmax over vocabulary dimension)
                                # log_probs shape: [batch, time, vocab]
                                predictions = log_probs.argmax(dim=-1)  # Shape: [batch, time]
                                
                                # Decode prediction using tokenizer
                                pred_ids = predictions[0].cpu().numpy()
                                if encoded_len is not None and len(encoded_len) > 0:
                                    max_len = min(encoded_len[0].item(), len(pred_ids))
                                    pred_ids = pred_ids[:max_len]
                                
                                # Remove blank tokens (CTC blank is usually last token or 0)
                                vocab_size = len(pl_module.decoder.vocabulary) if hasattr(pl_module.decoder, 'vocabulary') else 72
                                blank_id = vocab_size - 1  # Usually blank is last
                                pred_ids = [id for id in pred_ids if id != blank_id and id != 0]  # Remove blank and pad
                                
                                # Use tokenizer to decode
                                if hasattr(pl_module, 'tokenizer') and pl_module.tokenizer is not None:
                                    try:
                                        # Convert IDs to tokens using inverse vocabulary
                                        pred_tokens = [pl_module.tokenizer.inv_vocab.get(id, '<unk>') for id in pred_ids if id < len(pl_module.tokenizer.inv_vocab)]
                                        # Join tokens to get text (phonemes)
                                        pred_text = ' '.join(pred_tokens) if pred_tokens else '<empty>'
                                    except Exception as e:
                                        pred_text = f"Error decoding prediction: {e}"
                                elif hasattr(pl_module, 'decoding') and pl_module.decoding is not None:
                                    pred_text = pl_module.decoding.decode_tokens_to_str(
                                        pl_module.decoding.decode_ids_to_tokens(pred_ids)
                                    )
                                else:
                                    pred_text = "N/A (no tokenizer)"
                                
                                # Decode reference
                                if transcript_length is not None and len(transcript_length) > 0:
                                    ref_ids = transcript[0][:transcript_length[0].item()].cpu().numpy()
                                else:
                                    ref_ids = transcript[0].cpu().numpy()
                                
                                # Remove blank/pad from reference too
                                ref_ids = [id for id in ref_ids if id != blank_id and id != 0]
                                
                                if hasattr(pl_module, 'tokenizer') and pl_module.tokenizer is not None:
                                    try:
                                        ref_tokens = [pl_module.tokenizer.inv_vocab.get(id, '<unk>') for id in ref_ids if id < len(pl_module.tokenizer.inv_vocab)]
                                        ref_text = ' '.join(ref_tokens) if ref_tokens else '<empty>'
                                    except Exception as e:
                                        ref_text = f"Error decoding reference: {e}"
                                elif hasattr(pl_module, 'decoding') and pl_module.decoding is not None:
                                    ref_text = pl_module.decoding.decode_tokens_to_str(
                                        pl_module.decoding.decode_ids_to_tokens(ref_ids)
                                    )
                                else:
                                    ref_text = "N/A (no tokenizer)"
                                
                                logging.info("=" * 60)
                                logging.info("VALIDATION SAMPLE OUTPUT:")
                                logging.info(f"Reference:  {ref_text}")
                                logging.info(f"Predicted: {pred_text}")
                                logging.info("=" * 60)
                            except Exception as e:
                                logging.warning(f"Could not decode validation sample: {e}")
                                import traceback
                                logging.warning(traceback.format_exc())
                    else:
                        logging.warning(f"Batch format unexpected: batch is {type(batch)}, length {len(batch) if hasattr(batch, '__len__') else 'N/A'}")
                except Exception as e:
                    logging.warning(f"Error logging validation samples: {e}")
                    import traceback
                    logging.warning(traceback.format_exc())
            else:
                logging.warning("No validation batch stored for sample logging")
    
    # Create callback for logging sample predictions and references (without WER)
    sample_callback = SampleLoggingCallback()
    
    # Setup optimizer - handle struct configs properly
    try:
        # Temporarily disable struct mode for the config
        was_struct = OmegaConf.is_struct(model.cfg)
        if was_struct:
            OmegaConf.set_struct(model.cfg, False)

        # Update optimizer config
        model.cfg.optim = OmegaConf.create({
            'name': 'adam',
            'lr': args.learning_rate,
            'weight_decay': 1e-5,
            'betas': [0.9, 0.999],
            'sched': {
                'name': 'CosineAnnealing',
                'warmup_steps': None,
                'warmup_ratio': 0.1,
                'min_lr': 1e-6,
            }
        })

        # Restore struct mode if it was enabled
        if was_struct:
            OmegaConf.set_struct(model.cfg, True)

    except Exception as e:
        logging.warning(f"Could not update optimizer config: {e}. Using default config.")
        # Fallback: try to update just the learning rate
        try:
            was_struct = OmegaConf.is_struct(model.cfg)
            if was_struct:
                OmegaConf.set_struct(model.cfg, False)
            if hasattr(model.cfg, 'optim') and hasattr(model.cfg.optim, 'lr'):
                model.cfg.optim.lr = args.learning_rate
            if was_struct:
                OmegaConf.set_struct(model.cfg, True)
        except Exception as e2:
            logging.warning(f"Could not update learning rate either: {e2}")
    
    model.setup_optimization()
    
    
    # Setup trainer without logger (exp_manager will handle it)
    trainer = pl.Trainer(
        devices=args.devices if args.devices > 0 else 'auto',
        accelerator='gpu' if torch.cuda.is_available() else 'cpu',
        max_epochs=args.max_epochs,
        precision=args.precision,
        log_every_n_steps=10,
        enable_checkpointing=False,  # Disable trainer checkpointing, exp_manager will handle it
        logger=False,  # Disable default logger, exp_manager will create it
        callbacks=[sample_callback],  # Add sample logging callback
    )

    # Setup experiment manager
    exp_manager(
        trainer,
        {
            'exp_dir': args.output_dir,
            'name': 'phoneme_ctc_conformer',
            'create_tensorboard_logger': True,
            'create_wandb_logger': False,
            'create_checkpoint_callback': True,  # Let exp_manager handle checkpointing
        }
    )
    
    # Train
    logging.info("Starting training...")
    logging.info(f"Model vocabulary size: {vocab_size}")
    logging.info(f"Training on {len(load_manifest(train_manifest_path))} samples from {train_manifest_path}")
    logging.info(f"Validating on {len(load_manifest(val_manifest_path))} samples from {val_manifest_path}")
    if test_processed_path and os.path.exists(test_processed_path):
        logging.info(f"Test set available: {len(load_manifest(test_processed_path))} samples from {test_processed_path}")
    
    # Resume from checkpoint if provided (for .ckpt files)
    ckpt_path = None
    if args.ckpt_path and not args.ckpt_path.endswith('.nemo'):
        ckpt_path = args.ckpt_path
        logging.info(f"Resuming training from checkpoint: {ckpt_path}")
    
    trainer.fit(model, ckpt_path=ckpt_path)
    
    # Save model
    model_save_path = os.path.join(args.output_dir, 'phoneme_ctc_model.nemo')
    model.save_to(model_save_path)
    logging.info(f"Model saved to {model_save_path}")


if __name__ == '__main__':
    main()

