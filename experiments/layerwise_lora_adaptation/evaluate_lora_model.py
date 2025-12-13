#!/usr/bin/env python3
"""
Evaluate a LoRA-finetuned Conformer CTC model.

This script properly loads the LoRA adapters from a checkpoint and evaluates WER.

IMPORTANT: The .nemo file saved by NeMo does NOT contain LoRA adapter weights.
           You must use the .ckpt (Lightning checkpoint) file which contains
           the full model state including LoRA adapters.

Usage:
    # Option 1: Load from Lightning checkpoint (.ckpt) - RECOMMENDED
    python evaluate_lora_model.py \
        --base_model_path /home/diyogpu1/experiments/accentedasr/models/stt_en_conformer_ctc_small.nemo \
        --checkpoint_path ./nemo_experiments_peft_lightning/selective_lora_6-8/2025-12-10_11-04-53/checkpoints/selective_lora_6-8--val_wer=0.2055-epoch=13.ckpt \
        --test_manifest /mnt/diyo_data/datasets/common_accent/val_manifest.json \
        --target_modules "*.layers.[6-8].*.linear_k" "*.layers.[6-8].*.linear_q" "*.layers.[6-8].*.linear_v" \
        --lora_rank 16 \
        --lora_alpha 32

    # Option 2: Load from saved adapter file (.pt)
    python evaluate_lora_model.py \
        --base_model_path /home/diyogpu1/experiments/accentedasr/models/stt_en_conformer_ctc_small.nemo \
        --adapter_path ./adapters/lora_adapter.pt \
        --test_manifest /mnt/diyo_data/datasets/common_accent/val_manifest.json \
        --target_modules "*.layers.[6-8].*.linear_k" "*.layers.[6-8].*.linear_q" "*.layers.[6-8].*.linear_v" \
        --lora_rank 16 \
        --lora_alpha 32
"""

import argparse
import os
import sys
import json

# Add project paths
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)
sys.path.insert(0, current_dir)

import torch
from tqdm import tqdm
import editdistance

from nemo.collections.asr.models import ASRModel
from nemo.utils import logging

from nemo_asr_peft import LoRA, load_adapter


def load_manifest(manifest_path):
    """Load manifest file and return list of (audio_path, text) tuples."""
    data = []
    with open(manifest_path, 'r') as f:
        for line in f:
            item = json.loads(line.strip())
            data.append({
                'audio_filepath': item['audio_filepath'],
                'text': item['text'],
                'duration': item.get('duration', 0)
            })
    return data


def compute_wer(predictions, references):
    """Compute Word Error Rate."""
    total_errors = 0
    total_words = 0
    
    for pred, ref in zip(predictions, references):
        pred_words = pred.lower().split()
        ref_words = ref.lower().split()
        
        errors = editdistance.eval(pred_words, ref_words)
        total_errors += errors
        total_words += len(ref_words)
    
    return total_errors / total_words if total_words > 0 else 0.0


def load_model_with_lora_from_ckpt(base_model_path, checkpoint_path, lora_config):
    """
    Load a model with LoRA adapters from a Lightning checkpoint.
    
    This is the proper way to load a LoRA-finetuned model for evaluation.
    
    Args:
        base_model_path: Path to the base .nemo model
        checkpoint_path: Path to the Lightning .ckpt checkpoint
        lora_config: Dictionary with LoRA configuration
    
    Returns:
        Model with LoRA adapters loaded and ready for inference
    """
    logging.info(f"Loading base model from: {base_model_path}")
    model = ASRModel.restore_from(restore_path=base_model_path)
    
    # Create LoRA instance with same config as training
    lora = LoRA(
        target_modules=lora_config['target_modules'],
        exclude_modules=lora_config.get('exclude_modules', []),
        dim=lora_config['rank'],
        alpha=lora_config['alpha'],
        dropout=lora_config.get('dropout', 0.0),
        dropout_position=lora_config.get('dropout_position', 'pre'),
    )
    
    # Apply LoRA structure to model (creates adapter modules)
    logging.info("Applying LoRA structure to model...")
    lora(model)
    
    # Load checkpoint weights
    logging.info(f"Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # Extract state dict from checkpoint
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    
    # Load state dict into model
    # The checkpoint contains both base model weights and LoRA adapter weights
    model.load_state_dict(state_dict, strict=False)
    
    # Count LoRA parameters
    lora_params = sum(p.numel() for n, p in model.named_parameters() 
                      if 'lora_A' in n or 'lora_B' in n)
    total_params = sum(p.numel() for p in model.parameters())
    
    logging.info(f"Loaded model with {total_params:,} total parameters")
    logging.info(f"  LoRA adapter parameters: {lora_params:,}")
    
    # Verify LoRA weights are loaded (not all zeros)
    for name, param in model.named_parameters():
        if 'lora_A' in name:
            if param.abs().max() < 1e-10:
                logging.warning(f"LoRA parameter {name} appears to be all zeros!")
            else:
                logging.debug(f"LoRA parameter {name} loaded correctly (max={param.abs().max():.6f})")
    
    return model


def main():
    parser = argparse.ArgumentParser(description='Evaluate LoRA-finetuned ASR model')
    
    # Model paths
    parser.add_argument('--base_model_path', type=str, required=True,
                        help='Path to base .nemo model')
    parser.add_argument('--checkpoint_path', type=str, default=None,
                        help='Path to Lightning .ckpt checkpoint (recommended)')
    parser.add_argument('--adapter_path', type=str, default=None,
                        help='Path to saved adapter .pt file (alternative)')
    parser.add_argument('--nemo_path', type=str, default=None,
                        help='Path to .nemo file (WARNING: may not contain LoRA weights)')
    
    # Test data
    parser.add_argument('--test_manifest', type=str, required=True,
                        help='Path to test manifest file')
    
    # LoRA configuration (must match training)
    parser.add_argument('--target_modules', type=str, nargs='+',
                        default=['*.layers.[6-7].*.linear_v'],
                        help='Target modules for LoRA')
    parser.add_argument('--exclude_modules', type=str, nargs='+', default=[],
                        help='Modules to exclude from LoRA')
    parser.add_argument('--lora_rank', type=int, default=8,
                        help='LoRA rank (must match training)')
    parser.add_argument('--lora_alpha', type=int, default=16,
                        help='LoRA alpha (must match training)')
    parser.add_argument('--lora_dropout', type=float, default=0.0,
                        help='LoRA dropout')
    
    # Inference settings
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size for inference')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use')
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.checkpoint_path is None and args.adapter_path is None and args.nemo_path is None:
        raise ValueError("Must provide one of: --checkpoint_path, --adapter_path, or --nemo_path")
    
    # LoRA configuration
    lora_config = {
        'target_modules': args.target_modules,
        'exclude_modules': args.exclude_modules,
        'rank': args.lora_rank,
        'alpha': args.lora_alpha,
        'dropout': args.lora_dropout,
    }
    
    # Load model with appropriate method
    if args.checkpoint_path:
        logging.info("Loading model from Lightning checkpoint (includes LoRA weights)")
        model = load_model_with_lora_from_ckpt(
            args.base_model_path, 
            args.checkpoint_path,
            lora_config
        )
    elif args.adapter_path:
        logging.info("Loading model from adapter file")
        model = ASRModel.restore_from(restore_path=args.base_model_path)
        model = load_adapter(
            model,
            adapter_path=args.adapter_path,
            target_modules=args.target_modules,
            dim=args.lora_rank,
            alpha=args.lora_alpha,
        )
    elif args.nemo_path:
        logging.warning("=" * 60)
        logging.warning("WARNING: Loading from .nemo file may NOT include LoRA weights!")
        logging.warning("The WER may be much higher than during training.")
        logging.warning("Use --checkpoint_path instead for accurate evaluation.")
        logging.warning("=" * 60)
        model = ASRModel.restore_from(restore_path=args.nemo_path)
    
    # Move to device and set to eval mode
    model = model.to(args.device)
    model.eval()
    
    # Load test data
    logging.info(f"Loading test manifest: {args.test_manifest}")
    test_data = load_manifest(args.test_manifest)
    logging.info(f"  Total samples: {len(test_data)}")
    
    # Run inference
    logging.info("Running inference...")
    audio_paths = [item['audio_filepath'] for item in test_data]
    references = [item['text'] for item in test_data]
    
    predictions = []
    
    with torch.no_grad():
        # Process in batches
        for i in tqdm(range(0, len(audio_paths), args.batch_size), desc="Transcribing"):
            batch_paths = audio_paths[i:i + args.batch_size]
            batch_preds = model.transcribe(batch_paths, batch_size=len(batch_paths))
            
            # Handle different return types
            if isinstance(batch_preds, tuple):
                batch_preds = batch_preds[0]
            
            predictions.extend(batch_preds)
    
    # Compute WER
    wer = compute_wer(predictions, references)
    
    logging.info("=" * 60)
    logging.info(f"EVALUATION RESULTS")
    logging.info("=" * 60)
    logging.info(f"Test manifest: {args.test_manifest}")
    logging.info(f"Number of samples: {len(test_data)}")
    logging.info(f"Word Error Rate (WER): {wer:.4f} ({wer*100:.2f}%)")
    logging.info("=" * 60)
    
    # Show some examples
    logging.info("\nSample predictions:")
    for i in range(min(5, len(predictions))):
        logging.info(f"  REF: {references[i]}")
        logging.info(f"  HYP: {predictions[i]}")
        logging.info("")
    
    return wer


if __name__ == '__main__':
    main()
