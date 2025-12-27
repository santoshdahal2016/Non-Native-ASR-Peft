#!/usr/bin/env python3
"""
Convert PyTorch Lightning checkpoint to NeMo .nemo file.

This script loads a checkpoint file and converts it to NeMo's native .nemo format.

Usage:
    python ckpt_to_nemo.py \
        --ckpt_path /path/to/checkpoint.ckpt \
        --output_dir /path/to/output \
        --output_name model.nemo
"""

import argparse
import os
import torch
from omegaconf import OmegaConf

from nemo.collections.asr.models import EncDecCTCModel
from nemo.utils import logging

from phoneme_processing import (
    load_manifest,
    PhonemeTokenizer,
    create_phoneme_tokenizer
)


def load_tokenizer_from_vocab(tokenizer_dir: str) -> PhonemeTokenizer:
    """Load tokenizer from vocab.txt file."""
    vocab_path = os.path.join(tokenizer_dir, 'vocab.txt')
    if not os.path.exists(vocab_path):
        raise FileNotFoundError(f"Tokenizer vocab file not found: {vocab_path}")
    
    phonemes = []
    with open(vocab_path, 'r', encoding='utf-8') as f:
        for line in f:
            phoneme = line.strip()
            if phoneme:
                phonemes.append(phoneme)
    
    logging.info(f"Loaded {len(phonemes)} phonemes from {vocab_path}")
    tokenizer = PhonemeTokenizer(vocab=phonemes)
    return tokenizer


def create_model_from_tokenizer(tokenizer: PhonemeTokenizer, sample_rate: int = 16000) -> EncDecCTCModel:
    """Create model structure matching the training configuration."""
    vocab_size = tokenizer.vocab_size
    
    # Create labels list in order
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
    
    logging.info(f"Created model structure with {vocab_size} phoneme classes")
    logging.info(f"Model architecture: {model.cfg.encoder.n_layers} layers, {model.cfg.encoder.d_model} hidden dim")
    
    return model


def load_checkpoint_weights(model: EncDecCTCModel, ckpt_path: str) -> EncDecCTCModel:
    """Load weights from checkpoint into model."""
    logging.info(f"Loading checkpoint from: {ckpt_path}")
    
    # Load checkpoint
    checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    
    # Extract state dict
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    
    # Remove 'model.' prefix if present (PyTorch Lightning sometimes adds this)
    new_state_dict = {}
    for key, value in state_dict.items():
        if key.startswith('model.'):
            new_key = key[6:]  # Remove 'model.' prefix
            new_state_dict[new_key] = value
        else:
            new_state_dict[key] = value
    
    # Load state dict into model
    missing_keys, unexpected_keys = model.load_state_dict(new_state_dict, strict=False)
    
    if missing_keys:
        logging.warning(f"Missing keys in checkpoint: {len(missing_keys)} keys")
        if len(missing_keys) <= 10:
            for key in missing_keys:
                logging.warning(f"  - {key}")
        else:
            logging.warning(f"  (showing first 10 of {len(missing_keys)})")
            for key in list(missing_keys)[:10]:
                logging.warning(f"  - {key}")
    
    if unexpected_keys:
        logging.warning(f"Unexpected keys in checkpoint: {len(unexpected_keys)} keys")
        if len(unexpected_keys) <= 10:
            for key in unexpected_keys:
                logging.warning(f"  - {key}")
        else:
            logging.warning(f"  (showing first 10 of {len(unexpected_keys)})")
            for key in list(unexpected_keys)[:10]:
                logging.warning(f"  - {key}")
    
    logging.info("Checkpoint weights loaded successfully")
    
    return model


def main():
    parser = argparse.ArgumentParser(
        description='Convert PyTorch Lightning checkpoint to NeMo .nemo file'
    )
    parser.add_argument(
        '--ckpt_path',
        type=str,
        required=True,
        help='Path to PyTorch Lightning checkpoint file (.ckpt)'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default=None,
        help='Output directory for .nemo file (default: same directory as checkpoint)'
    )
    parser.add_argument(
        '--output_name',
        type=str,
        default=None,
        help='Output .nemo filename (default: based on checkpoint name)'
    )
    parser.add_argument(
        '--tokenizer_dir',
        type=str,
        default=None,
        help='Directory containing tokenizer vocab.txt (default: infer from output_dir)'
    )
    parser.add_argument(
        '--sample_rate',
        type=int,
        default=16000,
        help='Audio sample rate (default: 16000)'
    )
    
    args = parser.parse_args()
    
    # Validate checkpoint exists
    if not os.path.exists(args.ckpt_path):
        raise FileNotFoundError(f"Checkpoint file not found: {args.ckpt_path}")
    
    # Determine output directory
    if args.output_dir is None:
        # Use directory containing checkpoint
        args.output_dir = os.path.dirname(os.path.abspath(args.ckpt_path))
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Determine tokenizer directory
    if args.tokenizer_dir is None:
        # Try to infer from output_dir (look for tokenizer subdirectory)
        possible_tokenizer_dir = os.path.join(args.output_dir, 'tokenizer')
        if os.path.exists(possible_tokenizer_dir):
            args.tokenizer_dir = possible_tokenizer_dir
        else:
            # Try going up one level (if output_dir is checkpoint directory)
            parent_tokenizer_dir = os.path.join(os.path.dirname(args.output_dir), 'tokenizer')
            if os.path.exists(parent_tokenizer_dir):
                args.tokenizer_dir = parent_tokenizer_dir
            else:
                # Default to output_dir/tokenizer
                args.tokenizer_dir = possible_tokenizer_dir
    
    if not os.path.exists(args.tokenizer_dir):
        raise FileNotFoundError(
            f"Tokenizer directory not found: {args.tokenizer_dir}\n"
            f"Please specify --tokenizer_dir or ensure tokenizer/vocab.txt exists in output directory."
        )
    
    # Determine output filename
    if args.output_name is None:
        # Generate from checkpoint name
        ckpt_basename = os.path.basename(args.ckpt_path)
        if ckpt_basename.endswith('.ckpt'):
            output_name = ckpt_basename[:-5] + '.nemo'
        else:
            output_name = ckpt_basename + '.nemo'
    else:
        output_name = args.output_name
        if not output_name.endswith('.nemo'):
            output_name += '.nemo'
    
    output_path = os.path.join(args.output_dir, output_name)
    
    logging.info("=" * 60)
    logging.info("Converting checkpoint to .nemo file")
    logging.info("=" * 60)
    logging.info(f"Checkpoint: {args.ckpt_path}")
    logging.info(f"Tokenizer: {args.tokenizer_dir}")
    logging.info(f"Output: {output_path}")
    logging.info("=" * 60)
    
    # Step 1: Load tokenizer
    logging.info("Step 1: Loading tokenizer...")
    tokenizer = load_tokenizer_from_vocab(args.tokenizer_dir)
    logging.info(f"Tokenizer loaded with vocabulary size: {tokenizer.vocab_size}")
    
    # Step 2: Create model structure
    logging.info("Step 2: Creating model structure...")
    model = create_model_from_tokenizer(tokenizer, sample_rate=args.sample_rate)
    
    # Step 3: Load checkpoint weights
    logging.info("Step 3: Loading checkpoint weights...")
    model = load_checkpoint_weights(model, args.ckpt_path)
    
    # Step 4: Save as .nemo file
    logging.info("Step 4: Saving as .nemo file...")
    model.save_to(output_path)
    
    logging.info("=" * 60)
    logging.info("Conversion complete!")
    logging.info(f"Model saved to: {output_path}")
    logging.info("=" * 60)


if __name__ == '__main__':
    main()

