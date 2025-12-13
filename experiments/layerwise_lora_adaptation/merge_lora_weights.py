#!/usr/bin/env python3
"""
Merge LoRA adapter weights into the base model and save as a standard .nemo file.

This script takes a base model and a LoRA checkpoint, merges the LoRA weights
permanently into the base model weights, and saves a new .nemo file that can
be used without any LoRA code.

The merge operation computes: W_merged = W_base + (B @ A) * (alpha / rank)

Usage:
    python merge_lora_weights.py \
        --base_model_path /home/diyogpu1/experiments/accentedasr/models/stt_en_conformer_ctc_small.nemo \
        --checkpoint_path ./nemo_experiments_peft_lightning/selective_lora_6-8/2025-12-10_11-04-53/checkpoints/selective_lora_6-8--val_wer=0.2055-epoch=13.ckpt \
        --output_path ./merged_models/conformer_ctc_small_lora_merged.nemo \
        --target_modules "*.layers.[6-8].*.linear_k" "*.layers.[6-8].*.linear_q" "*.layers.[6-8].*.linear_v" \
        --lora_rank 16 \
        --lora_alpha 32
"""

import argparse
import os
import sys

# Add project paths
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)
sys.path.insert(0, current_dir)

import torch
import torch.nn as nn
from pathlib import Path

from nemo.collections.asr.models import ASRModel
from nemo.utils import logging

from nemo_asr_peft import LoRA
from nemo_asr_peft.lora import LoRALinear, LinearLoRAAdapter


def merge_lora_into_linear(lora_wrapped: LoRALinear) -> nn.Linear:
    """
    Merge LoRA adapter weights into the base linear layer.
    
    Computes: W_merged = W_base + (B @ A) * scale
    
    Args:
        lora_wrapped: A LoRALinear wrapper containing base linear and LoRA adapter
    
    Returns:
        A new nn.Linear with merged weights
    """
    base_linear = lora_wrapped.to_wrap
    adapter = lora_wrapped.adapter
    
    # Get base weight: [out_features, in_features]
    base_weight = base_linear.weight.data.clone()
    base_bias = base_linear.bias.data.clone() if base_linear.bias is not None else None
    
    # Get LoRA weights
    # lora_A.weight: [rank, in_features]
    # lora_B.weight: [out_features, rank]
    lora_A_weight = adapter.lora_A.weight.data  # [rank, in_features]
    lora_B_weight = adapter.lora_B.weight.data  # [out_features, rank]
    scale = adapter.scale  # alpha / rank
    
    # Compute merged weight: W + B @ A * scale
    # B @ A: [out_features, rank] @ [rank, in_features] = [out_features, in_features]
    delta_weight = lora_B_weight @ lora_A_weight * scale
    merged_weight = base_weight + delta_weight
    
    # Create new linear layer with merged weights
    merged_linear = nn.Linear(
        base_linear.in_features,
        base_linear.out_features,
        bias=base_bias is not None
    )
    merged_linear.weight.data = merged_weight
    if base_bias is not None:
        merged_linear.bias.data = base_bias
    
    return merged_linear


def merge_lora_weights_recursive(module: nn.Module, prefix: str = "") -> int:
    """
    Recursively find and merge all LoRA layers in a model.
    
    Args:
        module: The module to process
        prefix: Current module path prefix
    
    Returns:
        Number of layers merged
    """
    merged_count = 0
    
    for name, child in list(module.named_children()):
        full_name = f"{prefix}.{name}" if prefix else name
        
        if isinstance(child, LoRALinear):
            # Merge LoRA into base linear
            merged_linear = merge_lora_into_linear(child)
            
            # Move to same device
            device = next(child.parameters()).device
            merged_linear = merged_linear.to(device)
            
            # Replace the LoRA-wrapped module with merged linear
            setattr(module, name, merged_linear)
            
            logging.info(f"Merged LoRA: {full_name}")
            merged_count += 1
        else:
            # Recursively process children
            merged_count += merge_lora_weights_recursive(child, full_name)
    
    return merged_count


def load_and_merge_lora(
    base_model_path: str,
    checkpoint_path: str,
    lora_config: dict,
    output_path: str = None
) -> ASRModel:
    """
    Load base model, apply LoRA structure, load checkpoint weights, 
    merge LoRA into base weights, and optionally save.
    
    Args:
        base_model_path: Path to base .nemo model
        checkpoint_path: Path to Lightning .ckpt checkpoint with LoRA weights
        lora_config: Dictionary with LoRA configuration (target_modules, rank, alpha, etc.)
        output_path: Optional path to save merged .nemo model
    
    Returns:
        Model with LoRA weights merged into base weights
    """
    # Load base model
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
    
    # Apply LoRA structure to model
    logging.info("Applying LoRA structure to model...")
    lora(model)
    
    # Count LoRA modules before loading
    lora_modules = sum(1 for m in model.modules() if isinstance(m, LoRALinear))
    logging.info(f"Created {lora_modules} LoRA-wrapped modules")
    
    # Load checkpoint weights
    logging.info(f"Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # Extract state dict
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    
    # Load state dict
    model.load_state_dict(state_dict, strict=False)
    
    # Verify LoRA weights are loaded
    lora_params_loaded = 0
    for name, param in model.named_parameters():
        if 'lora_A' in name or 'lora_B' in name:
            if param.abs().max() > 1e-10:
                lora_params_loaded += 1
    logging.info(f"Loaded {lora_params_loaded} non-zero LoRA parameter tensors")
    
    # Merge LoRA weights into base model
    logging.info("Merging LoRA weights into base model...")
    merged_count = merge_lora_weights_recursive(model)
    logging.info(f"Merged {merged_count} LoRA layers into base model")
    
    # Verify no LoRA modules remain
    remaining_lora = sum(1 for m in model.modules() if isinstance(m, LoRALinear))
    if remaining_lora > 0:
        logging.warning(f"Warning: {remaining_lora} LoRA modules remain unmerged!")
    else:
        logging.info("All LoRA modules successfully merged")
    
    # Save merged model if output path provided
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        logging.info(f"Saving merged model to: {output_path}")
        model.save_to(str(output_path))
        logging.info(f"Merged model saved successfully!")
        
        # Verify saved model
        file_size_mb = output_path.stat().st_size / (1024 * 1024)
        logging.info(f"  File size: {file_size_mb:.2f} MB")
    
    return model


def main():
    parser = argparse.ArgumentParser(
        description='Merge LoRA weights into base model and save as .nemo'
    )
    
    # Model paths
    parser.add_argument('--base_model_path', type=str, required=True,
                        help='Path to base .nemo model')
    parser.add_argument('--checkpoint_path', type=str, required=True,
                        help='Path to Lightning .ckpt checkpoint with LoRA weights')
    parser.add_argument('--output_path', type=str, required=True,
                        help='Path to save merged .nemo model')
    
    # LoRA configuration (must match training)
    parser.add_argument('--target_modules', type=str, nargs='+',
                        default=['*.layers.[6-7].*.linear_v'],
                        help='Target modules for LoRA (must match training)')
    parser.add_argument('--exclude_modules', type=str, nargs='+', default=[],
                        help='Modules to exclude from LoRA')
    parser.add_argument('--lora_rank', type=int, default=8,
                        help='LoRA rank (must match training)')
    parser.add_argument('--lora_alpha', type=int, default=16,
                        help='LoRA alpha (must match training)')
    parser.add_argument('--lora_dropout', type=float, default=0.0,
                        help='LoRA dropout')
    
    # Optional: verify merged model
    parser.add_argument('--verify', action='store_true',
                        help='Verify merged model by reloading and checking')
    parser.add_argument('--test_manifest', type=str, default=None,
                        help='Optional test manifest for verification')
    
    args = parser.parse_args()
    
    # LoRA configuration
    lora_config = {
        'target_modules': args.target_modules,
        'exclude_modules': args.exclude_modules,
        'rank': args.lora_rank,
        'alpha': args.lora_alpha,
        'dropout': args.lora_dropout,
    }
    
    logging.info("=" * 60)
    logging.info("LoRA Weight Merge Tool")
    logging.info("=" * 60)
    logging.info(f"Base model: {args.base_model_path}")
    logging.info(f"Checkpoint: {args.checkpoint_path}")
    logging.info(f"Output: {args.output_path}")
    logging.info(f"LoRA config: rank={args.lora_rank}, alpha={args.lora_alpha}")
    logging.info(f"Target modules: {args.target_modules}")
    logging.info("=" * 60)
    
    # Merge and save
    merged_model = load_and_merge_lora(
        base_model_path=args.base_model_path,
        checkpoint_path=args.checkpoint_path,
        lora_config=lora_config,
        output_path=args.output_path
    )
    
    # Optional verification
    if args.verify:
        logging.info("\n" + "=" * 60)
        logging.info("Verifying merged model...")
        logging.info("=" * 60)
        
        # Reload the saved model
        logging.info(f"Reloading merged model from: {args.output_path}")
        reloaded_model = ASRModel.restore_from(restore_path=args.output_path)
        
        # Check no LoRA modules
        lora_modules = sum(1 for m in reloaded_model.modules() if isinstance(m, LoRALinear))
        logging.info(f"LoRA modules in reloaded model: {lora_modules} (should be 0)")
        
        # Count parameters
        total_params = sum(p.numel() for p in reloaded_model.parameters())
        logging.info(f"Total parameters: {total_params:,}")
        
        # Optional: quick transcription test
        if args.test_manifest:
            import json
            
            logging.info(f"\nRunning quick transcription test...")
            with open(args.test_manifest, 'r') as f:
                first_sample = json.loads(f.readline())
            
            reloaded_model = reloaded_model.cuda()
            reloaded_model.eval()
            
            with torch.no_grad():
                result = reloaded_model.transcribe([first_sample['audio_filepath']])
                if isinstance(result, tuple):
                    result = result[0]
            
            logging.info(f"  Audio: {first_sample['audio_filepath']}")
            logging.info(f"  Reference: {first_sample['text']}")
            logging.info(f"  Hypothesis: {result[0]}")
        
        logging.info("\nVerification complete!")
    
    logging.info("\n" + "=" * 60)
    logging.info("MERGE COMPLETE")
    logging.info("=" * 60)
    logging.info(f"Merged model saved to: {args.output_path}")
    logging.info("This model can now be used without any LoRA code!")
    logging.info("=" * 60)


if __name__ == '__main__':
    main()
