#!/usr/bin/env python3
"""
Standalone script to process manifest files and convert text to phonemes.

This script can be run independently to preprocess manifest files before training.

Usage:
    python process_manifests.py \
        --train_manifest /path/to/train_manifest.json \
        --val_manifest /path/to/val_manifest.json \
        --test_manifest /path/to/test_manifest.json \
        --output_dir ./processed_manifests
"""

import argparse
import os
from phoneme_processing import (
    process_manifest_to_phonemes,
    create_phoneme_tokenizer,
    G2P_AVAILABLE
)

try:
    from g2p_en import G2p
except ImportError:
    G2p = None

from nemo.utils import logging


def main():
    parser = argparse.ArgumentParser(
        description='Process manifest files and convert text to phonemes'
    )
    parser.add_argument(
        '--train_manifest',
        type=str,
        default=None,
        help='Path to training manifest file (JSONL format)'
    )
    parser.add_argument(
        '--val_manifest',
        type=str,
        default=None,
        help='Path to validation manifest file (JSONL format)'
    )
    parser.add_argument(
        '--test_manifest',
        type=str,
        default=None,
        help='Path to test manifest file (JSONL format, optional)'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='./processed_manifests',
        help='Output directory for processed manifests and tokenizer'
    )
    parser.add_argument(
        '--tokenizer_dir',
        type=str,
        default=None,
        help='Directory to save tokenizer (default: {output_dir}/tokenizer)'
    )
    
    args = parser.parse_args()
    
    # Validate inputs
    if not args.train_manifest and not args.val_manifest:
        raise ValueError("At least one of --train_manifest or --val_manifest must be provided")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Initialize G2P
    g2p = None
    if G2P_AVAILABLE:
        logging.info("Initializing G2P converter...")
        g2p = G2p()
    else:
        logging.warning("G2P not available. Using character-level tokenization.")
    
    # Process manifests
    all_phonemes = set()
    
    if args.train_manifest:
        if not os.path.exists(args.train_manifest):
            raise FileNotFoundError(f"Training manifest file not found: {args.train_manifest}")
        train_output = os.path.join(args.output_dir, 'train_phoneme_manifest.json')
        logging.info(f"Processing training manifest: {args.train_manifest}")
        train_phonemes = process_manifest_to_phonemes(
            args.train_manifest,
            train_output,
            g2p=g2p
        )
        all_phonemes.update(train_phonemes)
        logging.info(f"Saved processed training manifest to: {train_output}")
    
    if args.val_manifest:
        if not os.path.exists(args.val_manifest):
            raise FileNotFoundError(f"Validation manifest file not found: {args.val_manifest}")
        val_output = os.path.join(args.output_dir, 'val_phoneme_manifest.json')
        logging.info(f"Processing validation manifest: {args.val_manifest}")
        val_phonemes = process_manifest_to_phonemes(
            args.val_manifest,
            val_output,
            g2p=g2p
        )
        all_phonemes.update(val_phonemes)
        logging.info(f"Saved processed validation manifest to: {val_output}")
    
    if args.test_manifest:
        if not os.path.exists(args.test_manifest):
            logging.warning(f"Test manifest file not found: {args.test_manifest}. Skipping.")
        else:
            test_output = os.path.join(args.output_dir, 'test_phoneme_manifest.json')
            logging.info(f"Processing test manifest: {args.test_manifest}")
            test_phonemes = process_manifest_to_phonemes(
                args.test_manifest,
                test_output,
                g2p=g2p
            )
            all_phonemes.update(test_phonemes)
            logging.info(f"Saved processed test manifest to: {test_output}")
    
    # Create tokenizer from all phonemes
    if all_phonemes:
        tokenizer_dir = args.tokenizer_dir or os.path.join(args.output_dir, 'tokenizer')
        logging.info(f"Creating phoneme tokenizer from {len(all_phonemes)} unique phonemes...")
        tokenizer = create_phoneme_tokenizer(all_phonemes, tokenizer_dir)
        logging.info(f"Tokenizer created with vocabulary size: {tokenizer.vocab_size}")
        logging.info(f"Tokenizer saved to: {tokenizer_dir}")
    else:
        logging.warning("No phonemes found. Cannot create tokenizer.")
    
    logging.info("=" * 60)
    logging.info("Processing complete!")
    logging.info(f"Processed manifests saved to: {args.output_dir}")
    if all_phonemes:
        logging.info(f"Tokenizer saved to: {tokenizer_dir}")
    logging.info("=" * 60)


if __name__ == '__main__':
    main()

