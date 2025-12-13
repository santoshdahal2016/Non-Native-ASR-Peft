#!/usr/bin/env python3
"""
Script to finetune NeMo Conformer CTC model using PEFT with Lightning integration.

This script demonstrates how to use PEFT as a Lightning callback, similar to NeMo's LLM PEFT.
The PEFT transformation is applied automatically when training starts, after checkpoint loading.
# /mnt/diyo_data/datasets/svarah/test_manifest_normalized.json
Usage:
    python finetune_conformer_peft_lightning.py \
        --model_path /home/diyogpu1/experiments/accentedasr/models/stt_en_conformer_ctc_small.nemo \
        --train_manifest /mnt/diyo_data/datasets/common_accent/train_manifest.json \
        --val_manifest /mnt/diyo_data/datasets/common_accent/val_manifest.json \
        --target_modules "*.layers.[1-15].*.linear_k" "*.layers.[1-15].*.linear_q" "*.layers.[1-15].*.linear_v" \
        --lora_rank 16 \
        --experiment_name "selective_lora_1-15" \
        --lora_alpha 8 \
        --max_epochs 50 \
        --batch_size 16 \
        --learning_rate 1e-3 \
        --use_wandb \
        --wandb_project "selective_lora"
"""

import argparse
import os
import sys

# Add project root and current directory to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)
sys.path.insert(0, current_dir)  # For nemo_asr_peft in same directory

import lightning.pytorch as pl
from omegaconf import OmegaConf
from hydra.utils import instantiate

from nemo.collections.asr.models import ASRModel
from nemo.utils import logging
from nemo.utils.exp_manager import exp_manager
from nemo.utils.trainer_utils import resolve_trainer_cfg

from nemo_asr_peft import LoRA


def create_config(args):
    """Create a configuration dictionary for finetuning."""
    config = {
        'name': 'Conformer_CTC_PEFT_Lightning_Finetuning',
        'model': {
            'sample_rate': 16000,
            'train_ds': {
                'manifest_filepath': args.train_manifest,
                'sample_rate': 16000,
                'batch_size': args.batch_size,
                'shuffle': True,
                'num_workers': args.num_workers,
                'pin_memory': True,
                'max_duration': args.max_duration,
                'min_duration': args.min_duration,
                'is_tarred': False,
            },
            'validation_ds': {
                'manifest_filepath': args.val_manifest if args.val_manifest else args.train_manifest,
                'sample_rate': 16000,
                'batch_size': args.batch_size,
                'shuffle': False,
                'use_start_end_token': False,
                'num_workers': args.num_workers,
                'pin_memory': True,
            },
            'tokenizer': {
                'update_tokenizer': False,
            },
            'spec_augment': {
                '_target_': 'nemo.collections.asr.modules.SpectrogramAugmentation',
                'freq_masks': 2,
                'time_masks': 10,
                'freq_width': 27,
                'time_width': 0.05,
            },
            'optim': {
                'name': 'adamw',
                'lr': args.learning_rate,
                'betas': [0.9, 0.98],
                'weight_decay': args.weight_decay,
                'sched': {
                    'name': 'CosineAnnealing',
                    'warmup_steps': args.warmup_steps if args.warmup_steps is not None else None,
                    'warmup_ratio': 0.1 if args.warmup_steps is None else None,  # Use ratio if steps not specified
                    'min_lr': args.min_lr,
                }
            }
        },
        'trainer': {
            'devices': args.devices,
            'num_nodes': 1,
            'max_epochs': args.max_epochs,
            'max_steps': -1,
            'val_check_interval': 1.0,
            'accelerator': 'auto',
            'strategy': {
                '_target_': 'lightning.pytorch.strategies.DDPStrategy',
                'gradient_as_bucket_view': True,
            } if args.devices != 1 else None,
            'accumulate_grad_batches': args.accumulate_grad_batches,
            'gradient_clip_val': args.gradient_clip_val,
            'precision': args.precision,
            'log_every_n_steps': 10,
            'enable_progress_bar': True,
            'num_sanity_val_steps': 0,
            'check_val_every_n_epoch': 1,
            'sync_batchnorm': True,
            'enable_checkpointing': False,
            'logger': False,
            'benchmark': False,
        },
        'exp_manager': {
            'exp_dir': args.output_dir,
            'name': args.experiment_name,
            'create_tensorboard_logger': True,
            'create_checkpoint_callback': True,
            'checkpoint_callback_params': {
                'monitor': 'val_wer',
                'mode': 'min',
                'save_top_k': args.save_top_k,
                'always_save_nemo': True,
            },
            'resume_if_exists': args.resume,
            'resume_ignore_no_checkpoint': False,
            'create_wandb_logger': args.use_wandb,
            'wandb_logger_kwargs': {
                'name': args.experiment_name,
                'project': args.wandb_project if args.use_wandb else None,
            } if args.use_wandb else {},
        }
    }
    
    # Remove strategy if single device
    if config['trainer']['strategy'] is None:
        del config['trainer']['strategy']
    
    return OmegaConf.create(config)


def main():
    parser = argparse.ArgumentParser(
        description='Finetune NeMo Conformer CTC model with PEFT (Lightning callback integration)'
    )
    
    # Model and data paths
    parser.add_argument(
        '--model_path',
        type=str,
        default='stt_en_conformer_ctc_small.nemo',
        help='Path to the .nemo model file'
    )
    parser.add_argument(
        '--train_manifest',
        type=str,
        required=True,
        help='Path to training manifest file (JSONL format)'
    )
    parser.add_argument(
        '--val_manifest',
        type=str,
        default=None,
        help='Path to validation manifest file (JSONL format). If not provided, uses train_manifest.'
    )
    
    # PEFT configuration
    parser.add_argument(
        '--target_modules',
        type=str,
        nargs='+',
        default=['*.layers.[6-7].*.linear_v'],
        help='List of module patterns to apply PEFT to. Supports wildcards.'
    )
    parser.add_argument(
        '--exclude_modules',
        type=str,
        nargs='+',
        default=[],
        help='List of module patterns to exclude from PEFT'
    )
    parser.add_argument(
        '--lora_rank',
        type=int,
        default=8,
        help='LoRA rank (dimension of low-rank matrices)'
    )
    parser.add_argument(
        '--lora_alpha',
        type=int,
        default=16,
        help='LoRA alpha (scaling factor)'
    )
    parser.add_argument(
        '--lora_dropout',
        type=float,
        default=0.0,
        help='Dropout rate for LoRA layers'
    )
    parser.add_argument(
        '--lora_dropout_position',
        type=str,
        default='pre',
        choices=['pre', 'post'],
        help='Where to apply dropout: before or after LoRA computation'
    )
    
    # Training hyperparameters
    parser.add_argument(
        '--max_epochs',
        type=int,
        default=50,
        help='Maximum number of training epochs'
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
        default=1e-3,  # Higher default for LoRA (often needs 10x full fine-tuning LR)
        help='Learning rate (LoRA typically needs 5e-4 to 1e-3, much higher than full fine-tuning)'
    )
    parser.add_argument(
        '--weight_decay',
        type=float,
        default=1e-3,
        help='Weight decay for optimizer'
    )
    parser.add_argument(
        '--warmup_steps',
        type=int,
        default=None,
        help='Number of warmup steps for learning rate scheduler (if None, uses warmup_ratio=0.1)'
    )
    parser.add_argument(
        '--min_lr',
        type=float,
        default=5e-6,
        help='Minimum learning rate'
    )
    parser.add_argument(
        '--accumulate_grad_batches',
        type=int,
        default=1,
        help='Number of batches to accumulate gradients over'
    )
    parser.add_argument(
        '--gradient_clip_val',
        type=float,
        default=0.0,
        help='Gradient clipping value (0.0 to disable)'
    )
    
    # Data configuration
    parser.add_argument(
        '--max_duration',
        type=float,
        default=20.0,
        help='Maximum duration of audio samples in seconds'
    )
    parser.add_argument(
        '--min_duration',
        type=float,
        default=0.1,
        help='Minimum duration of audio samples in seconds'
    )
    parser.add_argument(
        '--num_workers',
        type=int,
        default=8,
        help='Number of data loading workers'
    )
    
    # Hardware configuration
    parser.add_argument(
        '--devices',
        type=int,
        default=-1,
        help='Number of GPUs to use (-1 for all available)'
    )
    parser.add_argument(
        '--precision',
        type=str,
        default='32',
        choices=['16', '32', 'bf16'],
        help='Training precision'
    )
    
    # Output configuration
    parser.add_argument(
        '--output_dir',
        type=str,
        default='./nemo_experiments_peft_lightning',
        help='Directory to save experiment outputs'
    )
    parser.add_argument(
        '--experiment_name',
        type=str,
        default='conformer_peft_lightning',
        help='Name of the experiment'
    )
    parser.add_argument(
        '--save_top_k',
        type=int,
        default=5,
        help='Number of top checkpoints to save'
    )
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Resume training from existing checkpoint if available'
    )
    
    # Logging
    parser.add_argument(
        '--use_wandb',
        action='store_true',
        help='Use Weights & Biases for logging'
    )
    parser.add_argument(
        '--wandb_project',
        type=str,
        default='nemo_asr_peft_lightning',
        help='Weights & Biases project name'
    )
    
    args = parser.parse_args()
    
    # Validate paths
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model file not found: {args.model_path}")
    if not os.path.exists(args.train_manifest):
        raise FileNotFoundError(f"Training manifest not found: {args.train_manifest}")
    if args.val_manifest and not os.path.exists(args.val_manifest):
        raise FileNotFoundError(f"Validation manifest not found: {args.val_manifest}")
    
    # Create configuration
    cfg = create_config(args)
    
    logging.info(f'Configuration:\n{OmegaConf.to_yaml(cfg)}')
    logging.info(f'PEFT Configuration (Lightning callback):')
    logging.info(f'  Target modules: {args.target_modules}')
    logging.info(f'  LoRA rank: {args.lora_rank}, alpha: {args.lora_alpha}, dropout: {args.lora_dropout}')
    
    # Create PEFT instance (will be used as Lightning callback)
    lora = LoRA(
        target_modules=args.target_modules,
        exclude_modules=args.exclude_modules,
        dim=args.lora_rank,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
        dropout_position=args.lora_dropout_position,
    )
    
    # Load model
    logging.info(f'Loading model from: {args.model_path}')
    asr_model = ASRModel.restore_from(restore_path=args.model_path)
    
    # CRITICAL FIX: Apply LoRA transformation BEFORE setting up optimizer
    # This ensures the optimizer only includes LoRA adapter parameters
    logging.info('Applying LoRA transformation to model...')
    lora(asr_model)
    logging.info('Freezing base model parameters...')
    lora.freeze_base_model(asr_model)
    
    # Verify LoRA is applied correctly
    total_params = sum(p.numel() for p in asr_model.parameters())
    trainable_params = sum(p.numel() for p in asr_model.parameters() if p.requires_grad)
    logging.info(f'After LoRA application: {total_params:,} total, {trainable_params:,} trainable ({100 * trainable_params / total_params:.2f}%)')
    
    if trainable_params == 0:
        raise RuntimeError("No trainable parameters found! LoRA adapters may not be properly initialized.")
    
    # Set PEFT as model_transform (for checkpointing, but transformation already applied)
    asr_model.model_transform = lora
    
    # Setup trainer with PEFT as callback
    trainer = pl.Trainer(**resolve_trainer_cfg(cfg.trainer), callbacks=[lora])
    
    # Setup experiment manager
    exp_manager(trainer, cfg.get("exp_manager", None))
    
    asr_model.set_trainer(trainer)
    
    # Setup data loaders
    logging.info('Setting up data loaders...')
    cfg_dict = OmegaConf.to_container(cfg.model, resolve=True)
    asr_model.setup_training_data(cfg_dict['train_ds'])
    asr_model.setup_multiple_validation_data(cfg_dict['validation_ds'])
    
    # Setup optimizer (now only LoRA parameters are trainable)
    logging.info('Setting up optimizer (only LoRA adapter parameters will be optimized)...')
    asr_model.setup_optimization(cfg.model.optim)
    
    # Verify optimizer has correct parameters
    if hasattr(asr_model, '_optimizer') and asr_model._optimizer is not None:
        opt_params = sum(len(g['params']) for g in asr_model._optimizer.param_groups)
        opt_elements = sum(p.numel() for g in asr_model._optimizer.param_groups for p in g['params'])
        logging.info(f'Optimizer has {opt_params} parameter groups with {opt_elements:,} total parameters')
        if opt_elements != trainable_params:
            logging.warning(f'Optimizer parameter count ({opt_elements:,}) does not match trainable parameters ({trainable_params:,})!')
    
    # Setup SpecAug
    if hasattr(cfg.model, 'spec_augment') and cfg.model.spec_augment is not None:
        logging.info('Setting up SpecAug...')
        asr_model.spec_augment = instantiate(cfg.model.spec_augment)
    
    # Start training
    # PEFT will be applied automatically by ModelTransform callback when training starts
    logging.info('Starting PEFT training (Lightning callback mode)...')
    logging.info('PEFT will be applied automatically when training starts (after checkpoint loading)')
    trainer.fit(asr_model)
    
    logging.info('PEFT training completed!')


if __name__ == '__main__':
    main()

