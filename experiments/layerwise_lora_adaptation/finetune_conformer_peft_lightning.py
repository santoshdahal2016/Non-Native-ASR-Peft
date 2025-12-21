#!/usr/bin/env python3
"""
Script to finetune NeMo Conformer CTC model using PEFT with Lightning integration.

This script demonstrates how to use PEFT as a Lightning callback, similar to NeMo's LLM PEFT.
The PEFT transformation is applied automatically when training starts, after checkpoint loading.

All configuration is done through config.yaml. The script will automatically load the config.yaml
file from the same directory.

Usage:
    python finetune_conformer_peft_lightning.py

Configuration:
    Edit config.yaml to set:
    - model_path: Path to the pre-trained .nemo model
    - train_manifest: Path to training manifest file
    - val_manifest: Path to validation manifest file
    - test_manifest: Path to test manifest file (optional)
    - peft: LoRA configuration (target_modules, lora_rank, lora_alpha, etc.)
    - training: Training hyperparameters (batch_size, learning_rate, max_epochs, etc.)
    - hardware: Hardware settings (devices, precision)
    - output: Output directory and experiment name
    - logging: Weights & Biases configuration

The script will automatically log test WER to Weights & Biases if enabled.
"""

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


def main():
    # Load config from YAML
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")
    cfg = OmegaConf.load(config_path)

    # Validate paths
    if not os.path.exists(cfg.model_path):
        raise FileNotFoundError(f"Model file not found: {cfg.model_path}")
    if not os.path.exists(cfg.train_manifest):
        raise FileNotFoundError(f"Training manifest not found: {cfg.train_manifest}")
    if cfg.val_manifest and not os.path.exists(cfg.val_manifest):
        raise FileNotFoundError(f"Validation manifest not found: {cfg.val_manifest}")

    # Build config for NeMo/Lightning
    nemo_cfg = {
        'name': cfg.model.name,
        'model': {
            'sample_rate': cfg.model.sample_rate,
            'train_ds': {
                'manifest_filepath': cfg.train_manifest,
                'sample_rate': cfg.model.sample_rate,
                'batch_size': cfg.training.batch_size,
                'shuffle': True,
                'num_workers': cfg.training.num_workers,
                'pin_memory': True,
                'max_duration': cfg.training.max_duration,
                'min_duration': cfg.training.min_duration,
                'is_tarred': False,
            },
            'validation_ds': {
                'manifest_filepath': cfg.val_manifest if cfg.val_manifest else cfg.train_manifest,
                'sample_rate': cfg.model.sample_rate,
                'batch_size': cfg.training.batch_size,
                'shuffle': False,
                'use_start_end_token': False,
                'num_workers': cfg.training.num_workers,
                'pin_memory': True,
            },
            'tokenizer': {
                'update_tokenizer': False,
            },
            'spec_augment': {
                '_target_': 'nemo.collections.asr.modules.SpectrogramAugmentation',
                'freq_masks': cfg.training.spec_augment.freq_masks,
                'time_masks': cfg.training.spec_augment.time_masks,
                'freq_width': cfg.training.spec_augment.freq_width,
                'time_width': cfg.training.spec_augment.time_width,
            },
            'optim': {
                'name': cfg.training.optimizer.name,
                'lr': cfg.training.learning_rate,
                'betas': cfg.training.optimizer.betas,
                'weight_decay': cfg.training.weight_decay,
                'sched': {
                    'name': cfg.training.scheduler.name,
                    'warmup_steps': cfg.training.warmup_steps if cfg.training.warmup_steps is not None else None,
                    'warmup_ratio': cfg.training.scheduler.warmup_ratio if cfg.training.warmup_steps is None else None,
                    'min_lr': cfg.training.min_lr,
                }
            }
        },
        'trainer': {
            'devices': cfg.hardware.devices,
            'num_nodes': cfg.trainer.num_nodes,
            'max_epochs': cfg.training.max_epochs,
            'max_steps': -1,
            'val_check_interval': cfg.trainer.val_check_interval,
            'accelerator': 'auto',
            'strategy': {
                '_target_': 'lightning.pytorch.strategies.DDPStrategy',
                'gradient_as_bucket_view': True,
            } if cfg.hardware.devices != 1 else None,
            'accumulate_grad_batches': cfg.training.accumulate_grad_batches,
            'gradient_clip_val': cfg.training.gradient_clip_val,
            'precision': cfg.hardware.precision,
            'log_every_n_steps': cfg.trainer.log_every_n_steps,
            'enable_progress_bar': cfg.trainer.enable_progress_bar,
            'num_sanity_val_steps': cfg.trainer.num_sanity_val_steps,
            'check_val_every_n_epoch': cfg.trainer.check_val_every_n_epoch,
            'sync_batchnorm': cfg.trainer.sync_batchnorm,
            'enable_checkpointing': cfg.trainer.enable_checkpointing,
            'logger': cfg.trainer.logger,
            'benchmark': cfg.trainer.benchmark,
        },
        'exp_manager': {
            'exp_dir': cfg.output.output_dir,
            'name': cfg.output.experiment_name,
            'create_tensorboard_logger': cfg.output.create_tensorboard_logger,
            'create_checkpoint_callback': cfg.output.create_checkpoint_callback,
            'checkpoint_callback_params': {
                'monitor': cfg.output.checkpoint_monitor,
                'mode': cfg.output.checkpoint_mode,
                'save_top_k': cfg.output.save_top_k,
                'always_save_nemo': cfg.output.always_save_nemo,
            },
            'resume_if_exists': cfg.output.resume,
            'resume_ignore_no_checkpoint': cfg.output.resume_ignore_no_checkpoint,
            'create_wandb_logger': cfg.logging.use_wandb,
            'wandb_logger_kwargs': {
                'name': cfg.output.experiment_name,
                'project': cfg.logging.wandb_project if cfg.logging.use_wandb else None,
            } if cfg.logging.use_wandb else {},
        }
    }
    if nemo_cfg['trainer']['strategy'] is None:
        del nemo_cfg['trainer']['strategy']
    nemo_cfg = OmegaConf.create(nemo_cfg)

    logging.info(f'Configuration:\n{OmegaConf.to_yaml(nemo_cfg)}')
    logging.info(f'PEFT Configuration (Lightning callback):')
    logging.info(f'  Target modules: {cfg.peft.target_modules}')
    logging.info(f'  LoRA rank: {cfg.peft.lora_rank}, alpha: {cfg.peft.lora_alpha}, dropout: {cfg.peft.lora_dropout}')

    # Create PEFT instance (will be used as Lightning callback)
    lora = LoRA(
        target_modules=cfg.peft.target_modules,
        exclude_modules=cfg.peft.exclude_modules,
        dim=cfg.peft.lora_rank,
        alpha=cfg.peft.lora_alpha,
        dropout=cfg.peft.lora_dropout,
        dropout_position=cfg.peft.lora_dropout_position,
    )

    # Load model
    logging.info(f'Loading model from: {cfg.model_path}')
    asr_model = ASRModel.restore_from(restore_path=cfg.model_path)

    # CRITICAL FIX: Apply LoRA transformation BEFORE setting up optimizer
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

    asr_model.model_transform = lora

    trainer = pl.Trainer(**resolve_trainer_cfg(nemo_cfg.trainer), callbacks=[lora])
    exp_manager(trainer, nemo_cfg.get("exp_manager", None))
    asr_model.set_trainer(trainer)

    logging.info('Setting up data loaders...')
    cfg_dict = OmegaConf.to_container(nemo_cfg.model, resolve=True)
    asr_model.setup_training_data(cfg_dict['train_ds'])
    asr_model.setup_multiple_validation_data(cfg_dict['validation_ds'])

    logging.info('Setting up optimizer (only LoRA adapter parameters will be optimized)...')
    asr_model.setup_optimization(nemo_cfg.model.optim)

    if hasattr(asr_model, '_optimizer') and asr_model._optimizer is not None:
        opt_params = sum(len(g['params']) for g in asr_model._optimizer.param_groups)
        opt_elements = sum(p.numel() for g in asr_model._optimizer.param_groups for p in g['params'])
        logging.info(f'Optimizer has {opt_params} parameter groups with {opt_elements:,} total parameters')
        if opt_elements != trainable_params:
            logging.warning(f'Optimizer parameter count ({opt_elements:,}) does not match trainable parameters ({trainable_params:,})!')

    if hasattr(nemo_cfg.model, 'spec_augment') and nemo_cfg.model.spec_augment is not None:
        logging.info('Setting up SpecAug...')
        asr_model.spec_augment = instantiate(nemo_cfg.model.spec_augment)

    logging.info('Starting PEFT training (Lightning callback mode)...')
    logging.info('PEFT will be applied automatically when training starts (after checkpoint loading)')
    trainer.fit(asr_model)

    logging.info('PEFT training completed!')

    # --- Test Evaluation ---
    if hasattr(cfg, 'test_manifest') and cfg.test_manifest:
        if not os.path.exists(cfg.test_manifest):
            logging.warning(f"Test manifest not found: {cfg.test_manifest}")
        else:
            logging.info(f"Running evaluation on test set: {cfg.test_manifest}")
            test_ds = {
                'manifest_filepath': cfg.test_manifest,
                'sample_rate': cfg.model.sample_rate,
                'batch_size': cfg.training.batch_size,
                'shuffle': False,
                'use_start_end_token': False,
                'num_workers': cfg.training.num_workers,
                'pin_memory': True,
            }
            asr_model.setup_test_data(test_ds)
            test_results = trainer.test(asr_model)
            logging.info(f"Test results: {test_results}")

            # Log to Weights & Biases if enabled
            if cfg.logging.use_wandb:
                try:
                    import wandb
                    wandb_run = wandb.run if wandb.run else wandb.init(project=cfg.logging.wandb_project, name=cfg.output.experiment_name)
                    if isinstance(test_results, list) and len(test_results) > 0:
                        test_metrics = test_results[0]
                        # Log all test metrics
                        wandb_run.log({f"test_{k}": v for k, v in test_metrics.items()})
                        # Specifically log test_wer to summary (appears in run summary table)
                        if 'test_wer' in test_metrics:
                            wandb_run.summary['test_wer'] = test_metrics['test_wer']
                            wandb_run.summary['test_wer_percent'] = test_metrics['test_wer'] * 100
                        logging.info("Logged test results to Weights & Biases.")
                        if 'test_wer' in test_metrics:
                            logging.info(f"Test WER: {test_metrics['test_wer']:.4f} ({test_metrics['test_wer']*100:.2f}%)")
                except ImportError:
                    logging.warning("wandb is not installed. Unable to log test results to Weights & Biases.")
                except Exception as e:
                    logging.warning(f"Failed to log test results to wandb: {e}")


if __name__ == '__main__':
    main()

