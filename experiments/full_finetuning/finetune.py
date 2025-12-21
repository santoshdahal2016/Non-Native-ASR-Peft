
"""
Full Fine-tuning of NeMo Conformer using YAML configuration.

Usage:
    python experiments/full_finetuning/finetune.py --config experiments/full_finetuning/config.yaml
    
    # Override specific values:
    python experiments/full_finetuning/finetune.py --config config.yaml training.epochs=100 training.lr=5e-5
"""

import argparse
import os
import lightning.pytorch as pl
from omegaconf import OmegaConf
import torch
from nemo.collections.asr.models import EncDecCTCModelBPE
from nemo.utils import logging


def load_config(config_path: str, overrides: list = None) -> OmegaConf:
    """Load YAML configuration and apply any CLI overrides."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    cfg = OmegaConf.load(config_path)
    
    # Apply CLI overrides (e.g., training.epochs=100)
    if overrides:
        override_cfg = OmegaConf.from_dotlist(overrides)
        cfg = OmegaConf.merge(cfg, override_cfg)
    
    return cfg


def main(cfg):
    # 1. Load the pre-trained model
    model_path = cfg.model.path
    if os.path.exists(model_path):
        logging.info(f"Loading local model from: {model_path}")
        model = EncDecCTCModelBPE.restore_from(restore_path=model_path)
    else:
        model_name = cfg.model.name
        logging.info(f"Loading pre-trained model: {model_name}")
        model = EncDecCTCModelBPE.from_pretrained(model_name=model_name)

    # 2. Update configuration for Fine-tuning
    # Create a temporary config update dictionary
    train_ds_config = {
        "manifest_filepath": cfg.data.train_manifest,
        "batch_size": cfg.training.batch_size,
        "num_workers": cfg.data.num_workers,
        "pin_memory": cfg.data.pin_memory,
        "shuffle": True,
        "sample_rate": cfg.data.sample_rate
    }
    
    val_ds_config = {
        "manifest_filepath": cfg.data.val_manifest,
        "batch_size": cfg.training.batch_size,
        "num_workers": cfg.data.num_workers,
        "pin_memory": cfg.data.pin_memory,
        "shuffle": False,
        "sample_rate": cfg.data.sample_rate
    }
    
    test_ds_config = {
        "manifest_filepath": cfg.data.test_manifest,
        "batch_size": cfg.training.batch_size,
        "num_workers": cfg.data.num_workers,
        "pin_memory": cfg.data.pin_memory,
        "shuffle": False,
        "sample_rate": cfg.data.sample_rate
    }

    # Apply the config changes
    model.setup_training_data(train_data_config=train_ds_config)
    model.setup_validation_data(val_data_config=val_ds_config)
    model.setup_test_data(test_data_config=test_ds_config)
    
    # Update optimizer settings - must update the full optim config
    model.cfg.optim.lr = cfg.training.lr
    if hasattr(cfg.optim, 'warmup_steps'):
        model.cfg.optim.sched.warmup_steps = cfg.optim.warmup_steps
    if hasattr(cfg.optim, 'min_lr'):
        model.cfg.optim.sched.min_lr = cfg.optim.min_lr
    
    # Re-initialize optimizer with new settings
    model.setup_optimization()

    # 3. Setup Trainer
    logger = True
    if cfg.logging.use_wandb:
        from lightning.pytorch.loggers import WandbLogger
        logger = WandbLogger(
            project=cfg.logging.wandb_project, 
            name=cfg.logging.experiment_name
        )

    trainer = pl.Trainer(
        devices=cfg.trainer.devices, 
        accelerator=cfg.trainer.accelerator, 
        max_epochs=cfg.training.epochs,
        precision=cfg.training.precision,
        log_every_n_steps=cfg.trainer.log_every_n_steps,
        enable_checkpointing=cfg.trainer.enable_checkpointing,
        logger=logger,
        accumulate_grad_batches=cfg.training.accumulate_grad_batches
    )

    # 4. Run Fine-tuning
    logging.info("Starting full fine-tuning...")
    logging.info(f"Config:\n{OmegaConf.to_yaml(cfg)}")
    trainer.fit(model)
    
    # 5. Evaluate on test set and log to wandb
    logging.info("Evaluating on test set...")
    trainer.test(model)
    
    # 6. Save the fine-tuned model
    os.makedirs(cfg.output.dir, exist_ok=True)
    save_path = os.path.join(cfg.output.dir, cfg.output.save_name)
    model.save_to(save_path)
    logging.info(f"Model saved to {save_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Full Fine-tuning of NeMo Conformer')
    
    parser.add_argument('--config', type=str, required=True,
                        help='Path to YAML configuration file')
    
    # Parse known args first, remaining args are config overrides
    args, overrides = parser.parse_known_args()
    
    # Load config and apply overrides
    cfg = load_config(args.config, overrides)
    
    main(cfg)
