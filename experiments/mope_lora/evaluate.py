#!/usr/bin/env python3
"""
Evaluate a MoPE-LoRA ASR model on test datasets.

Usage:
    # Evaluate any .nemo model directly (simplest - works for base or finetuned models)
    python evaluate.py \
        --model_path /path/to/model.nemo \
        --test_manifest /path/to/test_manifest.json

    # Evaluate MoPE-LoRA model from checkpoint (requires matching config)
    python evaluate.py \
        --model_path /home/diyogpu1/experiments/accentedasr/models/stt_en_conformer_ctc_small.nemo \
        --checkpoint_path /home/diyogpu1/experiments/accentedasr/mope_lora_experiments/mope_lora_conformer/2025-12-12_10-55-18/checkpoints/mope_lora_conformer--val_wer=0.1617-epoch=31.ckpt \
        --test_manifest /mnt/diyo_data/datasets/librispeechData/manifest/test_clean_manifest.json \
        --use_mope_lora \
        --num_experts 6 \
        --top_k 3 \
        --lora_rank 8 \
        --lora_alpha 16 \
        --gate_hidden_dim 88 \
        --target_modules "*.layers.[1-15].*.linear_v" "*.layers.[1-15].*.linear_q" "*.layers.[1-15].*.linear_k"
    
    # Evaluate using base model + trained .nemo file (alternative)
    python evaluate.py \
        --use_mope_lora \
        --base_model_path /home/diyogpu1/experiments/accentedasr/models/stt_en_conformer_ctc_small.nemo \
        --model_path /path/to/trained_mope_lora.nemo \
        --test_manifest /path/to/test_manifest.json \
        --gate_hidden_dim 44
"""

import argparse
import os
import sys
import json

# Add project paths
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
current_dir = os.path.dirname(os.path.abspath(__file__))
layerwise_lora_dir = os.path.join(os.path.dirname(current_dir), 'layerwise_lora_adaptation')
sys.path.insert(0, project_root)
sys.path.insert(0, current_dir)
sys.path.insert(0, layerwise_lora_dir)

import torch
from tqdm import tqdm
import editdistance

from nemo.collections.asr.models import ASRModel
from nemo.utils import logging

# Import MoPE-LoRA components
from mope_lora import MoPELoRA


def load_manifest(manifest_path):
    """Load manifest file and return list of dictionaries."""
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
        # Handle Hypothesis objects (from beam search) or strings
        if hasattr(pred, 'text'):
            pred_text = pred.text
        elif hasattr(pred, 'words'):
            pred_text = ' '.join(pred.words) if pred.words else ''
        else:
            pred_text = str(pred)
        
        pred_words = pred_text.lower().split()
        ref_words = ref.lower().split()
        
        errors = editdistance.eval(pred_words, ref_words)
        total_errors += errors
        total_words += len(ref_words)
    
    return total_errors / total_words if total_words > 0 else 0.0


def evaluate_model(model, test_manifest, batch_size=16):
    """
    Evaluate model on test data and compute WER.
    
    Args:
        model: ASR model
        test_manifest: Path to manifest file
        batch_size: Batch size for inference
    
    Returns:
        wer: Word Error Rate
        predictions: List of predicted texts
        references: List of reference texts
    """
    # Load test data
    logging.info(f"Loading test manifest: {test_manifest}")
    test_data = load_manifest(test_manifest)
    logging.info(f"  Total samples: {len(test_data)}")
    
    audio_paths = [item['audio_filepath'] for item in test_data]
    references = [item['text'] for item in test_data]
    
    predictions = []
    
    model.eval()
    with torch.no_grad():
        # Process in batches
        for i in tqdm(range(0, len(audio_paths), batch_size), desc="Transcribing"):
            batch_paths = audio_paths[i:i + batch_size]
            batch_preds = model.transcribe(batch_paths, batch_size=len(batch_paths))
            
            # Handle different return types
            if isinstance(batch_preds, tuple):
                batch_preds = batch_preds[0]
            
            # Extract text from Hypothesis objects if needed
            for pred in batch_preds:
                if hasattr(pred, 'text'):
                    predictions.append(pred.text)
                elif hasattr(pred, 'words'):
                    predictions.append(' '.join(pred.words) if pred.words else '')
                else:
                    predictions.append(str(pred))
    
    # Compute WER
    wer = compute_wer(predictions, references)
    
    return wer, predictions, references


def load_mope_lora_model(base_model_path, checkpoint_path, mope_config, device='cuda'):
    """
    Load a MoPE-LoRA model from checkpoint.
    
    Args:
        base_model_path: Path to base .nemo model
        checkpoint_path: Path to Lightning .ckpt checkpoint or .nemo file with MoPE-LoRA weights
        mope_config: Dictionary with MoPE-LoRA configuration
        device: Device to use
    
    Returns:
        Model with MoPE-LoRA adapters loaded
    """
    logging.info(f"Loading base model from: {base_model_path}")
    model = ASRModel.restore_from(restore_path=base_model_path)
    
    # Create MoPE-LoRA instance with same config as training
    mope_lora = MoPELoRA(
        target_modules=mope_config['target_modules'],
        exclude_modules=mope_config.get('exclude_modules', []),
        num_experts=mope_config['num_experts'],
        top_k=mope_config['top_k'],
        dim=mope_config['rank'],
        alpha=mope_config['alpha'],
        dropout=mope_config.get('dropout', 0.0),
        gate_hidden_dim=mope_config.get('gate_hidden_dim', None),
        gate_noise_std=mope_config.get('gate_noise_std', 0.1),
    )
    
    # Apply MoPE-LoRA structure to model
    logging.info("Applying MoPE-LoRA structure to model...")
    mope_lora(model)
    
    # Count parameters before loading
    mope_params = sum(p.numel() for n, p in model.named_parameters() 
                      if 'lora_A' in n or 'lora_B' in n or 'gate' in n or 'experts' in n)
    total_params = sum(p.numel() for p in model.parameters())
    logging.info(f"Model has {total_params:,} total parameters")
    logging.info(f"MoPE-LoRA parameters: {mope_params:,}")
    
    # Load checkpoint weights - handle both .ckpt and .nemo files
    logging.info(f"Loading weights from: {checkpoint_path}")
    
    if checkpoint_path.endswith('.nemo'):
        # Extract state dict from .nemo file
        import tempfile
        import tarfile
        
        with tempfile.TemporaryDirectory() as tmpdir:
            with tarfile.open(checkpoint_path, 'r:') as tar:
                tar.extractall(tmpdir)
            
            # Find the model weights file
            weights_path = os.path.join(tmpdir, 'model_weights.ckpt')
            if not os.path.exists(weights_path):
                # Try alternative name
                for f in os.listdir(tmpdir):
                    if f.endswith('.ckpt'):
                        weights_path = os.path.join(tmpdir, f)
                        break
            
            if os.path.exists(weights_path):
                state_dict = torch.load(weights_path, map_location='cpu', weights_only=False)
            else:
                raise FileNotFoundError(f"Could not find weights file in {checkpoint_path}")
    else:
        # Load .ckpt file directly (weights_only=False needed for Lightning checkpoints with OmegaConf)
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        
        # Extract state dict from checkpoint
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
    
    # Load state dict into model
    model.load_state_dict(state_dict, strict=False)
    
    # Verify MoPE-LoRA weights are loaded
    loaded_count = 0
    for name, param in model.named_parameters():
        if 'lora_A' in name or 'experts' in name:
            if param.abs().max() < 1e-10:
                logging.warning(f"MoPE-LoRA parameter {name} appears to be all zeros!")
            else:
                loaded_count += 1
    
    logging.info(f"Successfully loaded {loaded_count} MoPE-LoRA parameter groups")
    
    return model


def load_mope_lora_nemo(nemo_path, base_model_path, mope_config, device='cuda'):
    """
    Load a MoPE-LoRA model from a .nemo file that was saved during training.
    
    This function handles the architecture mismatch by:
    1. Loading the base model to get the correct architecture
    2. Applying MoPE-LoRA transformation
    3. Loading weights from the .nemo file
    
    Args:
        nemo_path: Path to trained .nemo file with MoPE-LoRA weights
        base_model_path: Path to original base .nemo model
        mope_config: Dictionary with MoPE-LoRA configuration
        device: Device to use
    
    Returns:
        Model with MoPE-LoRA weights loaded
    """
    return load_mope_lora_model(base_model_path, nemo_path, mope_config, device)


def main():
    parser = argparse.ArgumentParser(description='Evaluate MoPE-LoRA ASR model')
    
    # Model paths
    parser.add_argument('--model_path', type=str, 
                        default='/home/diyogpu1/experiments/accentedasr/models/stt_en_conformer_ctc_small.nemo',
                        help='Path to base .nemo model OR trained MoPE-LoRA .nemo file')
    parser.add_argument('--base_model_path', type=str, default=None,
                        help='Path to original base .nemo model (required when model_path is a MoPE-LoRA .nemo)')
    parser.add_argument('--checkpoint_path', type=str, default=None,
                        help='Path to checkpoint .ckpt file (alternative to using trained .nemo)')
    
    # Test data
    parser.add_argument('--test_manifest', type=str,
                        default='/mnt/diyo_data/datasets/librispeechData/manifest/test_clean_manifest.json',
                        help='Path to test manifest file')
    
    # MoPE-LoRA configuration
    parser.add_argument('--use_mope_lora', action='store_true',
                        help='Whether to use MoPE-LoRA (requires checkpoint_path or base_model_path)')
    parser.add_argument('--num_experts', type=int, default=4,
                        help='Number of experts (must match training)')
    parser.add_argument('--top_k', type=int, default=2,
                        help='Number of experts to activate (must match training)')
    parser.add_argument('--target_modules', type=str, nargs='+',
                        default=['*.layers.[1-15].*.linear_v', '*.layers.[1-15].*.linear_q', '*.layers.[1-15].*.linear_k'],
                        help='Target modules for MoPE-LoRA (must match training)')
    parser.add_argument('--exclude_modules', type=str, nargs='+', default=[],
                        help='Modules to exclude')
    parser.add_argument('--lora_rank', type=int, default=8,
                        help='LoRA rank (must match training)')
    parser.add_argument('--lora_alpha', type=int, default=16,
                        help='LoRA alpha (must match training)')
    parser.add_argument('--lora_dropout', type=float, default=0.0,
                        help='LoRA dropout')
    parser.add_argument('--gate_hidden_dim', type=int, default=None,
                        help='Gate hidden dimension (must match training). If None, defaults to input_dim//4 for old checkpoints or input_dim//2 for new.')
    parser.add_argument('--gate_noise_std', type=float, default=0.1,
                        help='Gate noise std during training')
    
    # Inference settings
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size for inference')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda or cpu)')
    
    # Output
    parser.add_argument('--output_file', type=str, default=None,
                        help='Path to save predictions (optional)')
    
    args = parser.parse_args()
    
    # MoPE-LoRA configuration dict
    mope_config = {
        'target_modules': args.target_modules,
        'exclude_modules': args.exclude_modules,
        'num_experts': args.num_experts,
        'top_k': args.top_k,
        'rank': args.lora_rank,
        'alpha': args.lora_alpha,
        'dropout': args.lora_dropout,
        'gate_hidden_dim': args.gate_hidden_dim,
        'gate_noise_std': args.gate_noise_std,
    }
    
    # Determine loading strategy based on arguments
    # 
    # Option 1: --use_mope_lora --base_model_path BASE --model_path TRAINED_NEMO
    #   -> Load base model, apply MoPE-LoRA structure, load weights from trained .nemo
    # 
    # Option 2: --use_mope_lora --model_path BASE --checkpoint_path CKPT
    #   -> Load base model, apply MoPE-LoRA structure, load weights from .ckpt
    # 
    # Option 3: --model_path REGULAR_NEMO (no MoPE-LoRA)
    #   -> Load .nemo file directly (for base model or non-MoPE-LoRA finetuned)
    
    if args.use_mope_lora:
        if args.base_model_path:
            # Option 1: base_model_path is the original model, model_path is the trained MoPE-LoRA .nemo
            logging.info("Loading MoPE-LoRA model using base model + trained .nemo...")
            logging.info(f"  Base model: {args.base_model_path}")
            logging.info(f"  Trained MoPE-LoRA: {args.model_path}")
            
            model = load_mope_lora_model(
                base_model_path=args.base_model_path,
                checkpoint_path=args.model_path,  # .nemo file works too
                mope_config=mope_config,
                device=args.device
            )
            
        elif args.checkpoint_path:
            # Option 2: model_path is base model, checkpoint_path is the .ckpt
            logging.info("Loading MoPE-LoRA model using base model + checkpoint...")
            logging.info(f"  Base model: {args.model_path}")
            logging.info(f"  Checkpoint: {args.checkpoint_path}")
            
            model = load_mope_lora_model(
                base_model_path=args.model_path,
                checkpoint_path=args.checkpoint_path,
                mope_config=mope_config,
                device=args.device
            )
        else:
            raise ValueError(
                "MoPE-LoRA evaluation requires either:\n"
                "  1. --base_model_path BASE --model_path TRAINED_NEMO (recommended)\n"
                "  2. --model_path BASE --checkpoint_path CHECKPOINT.ckpt\n\n"
                "The base model is the original untrained model (e.g., stt_en_conformer_ctc_small.nemo)\n"
                "The trained model is the .nemo or .ckpt file saved during MoPE-LoRA training."
            )
    
    elif args.checkpoint_path:
        # Load base model + checkpoint (non-MoPE-LoRA)
        logging.info(f"Loading model from: {args.model_path}")
        model = ASRModel.restore_from(restore_path=args.model_path)
        
        logging.info(f"Loading checkpoint from: {args.checkpoint_path}")
        checkpoint = torch.load(args.checkpoint_path, map_location='cpu')
        
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
        
        model.load_state_dict(state_dict, strict=False)
    else:
        # Fallback: load model_path directly
        logging.info(f"Loading model from: {args.model_path}")
        model = ASRModel.restore_from(restore_path=args.model_path)
    
    # Move to device
    model = model.to(args.device)
    
    # Run evaluation
    wer, predictions, references = evaluate_model(
        model, 
        args.test_manifest, 
        args.batch_size
    )
    
    # Print results
    logging.info("=" * 60)
    logging.info("EVALUATION RESULTS")
    logging.info("=" * 60)
    logging.info(f"Test manifest: {args.test_manifest}")
    logging.info(f"Number of samples: {len(predictions)}")
    logging.info(f"Word Error Rate (WER): {wer:.4f} ({wer*100:.2f}%)")
    logging.info("=" * 60)
    
    # Show some examples
    logging.info("\nSample predictions:")
    for i in range(min(5, len(predictions))):
        logging.info(f"  REF: {references[i]}")
        logging.info(f"  HYP: {predictions[i]}")
        logging.info("")
    
    # Save predictions if output file specified
    if args.output_file:
        results = {
            'wer': wer,
            'num_samples': len(predictions),
            'test_manifest': args.test_manifest,
            'model_path': args.model_path,
            'predictions': [
                {'reference': ref, 'hypothesis': hyp}
                for ref, hyp in zip(references, predictions)
            ]
        }
        
        with open(args.output_file, 'w') as f:
            json.dump(results, f, indent=2)
        logging.info(f"Results saved to: {args.output_file}")
    
    return wer


if __name__ == '__main__':
    main()
