"""
Base classes for PEFT (Parameter-Efficient Fine-Tuning) in ASR models.

This module provides the foundation for PEFT methods, similar to NeMo's LLM PEFT implementation.
"""

from abc import ABC, abstractmethod
from typing import Optional
import torch
import torch.nn as nn
import lightning.pytorch as pl
from nemo.utils import logging

from nemo_asr_peft.model_transform import ModelTransform


class PEFT(ABC, ModelTransform):
    """
    Abstract base class for Parameter-Efficient Fine-Tuning (PEFT) methods for ASR models.
    
    This class extends ModelTransform (PyTorch Lightning callback) to provide automatic
    PEFT application during training, similar to NeMo's LLM PEFT implementation.
    
    Key Features:
    - Automatically applies PEFT when training starts (after checkpoint loading)
    - Integrates with PyTorch Lightning's training loop
    - Can be used as a Lightning callback or applied manually
    
    Example (as Lightning callback):
        >>> from nemo.collections.asr.models import ASRModel
        >>> from nemo_asr_peft import LoRA
        >>> 
        >>> class MyASRModel(ASRModel):
        ...     def __init__(self, cfg, trainer=None):
        ...         super().__init__(cfg, trainer)
        ...         # Set PEFT as model_transform
        ...         self.model_transform = LoRA(
        ...             target_modules=['*.layers.[6-7].*.linear_v'],
        ...             dim=8,
        ...             alpha=16
        ...         )
        >>> 
        >>> model = MyASRModel(cfg)
        >>> trainer = pl.Trainer(callbacks=[model.model_transform])
        >>> trainer.fit(model)  # PEFT applied automatically
    
    Example (manual application):
        >>> from nemo_asr_peft import LoRA
        >>> 
        >>> lora = LoRA(target_modules=['*.layers.[6-7].*.linear_v'], dim=8)
        >>> model = ASRModel.restore_from('model.nemo')
        >>> lora(model)  # Apply manually
    """
    
    def __init__(self):
        ModelTransform.__init__(self)
        self._transform_applied = False
    
    @abstractmethod
    def transform(self, module: nn.Module, name: Optional[str] = None, prefix: Optional[str] = None) -> nn.Module:
        """
        Transform a single module according to the PEFT method.
        
        Args:
            module: The individual module to be transformed.
            name: The name of the module within the model structure.
            prefix: A prefix to be added to the module name, typically used for nested modules.
        
        Returns:
            The transformed module. This can be the original module with modifications,
            a new module replacing the original, or the original module if no transformation is needed.
        """
        raise NotImplementedError("The transform method should be implemented by subclasses.")
    
    def __call__(self, model: nn.Module) -> nn.Module:
        """
        Apply PEFT transformation to all modules in the model.
        
        This method recursively traverses the model and applies the transform method
        to each module that matches the PEFT criteria.
        
        When used as a Lightning callback, this is called automatically by ModelTransform.
        When used manually, this can be called directly.
        
        Args:
            model: The model to apply PEFT to.
        
        Returns:
            The model with PEFT applied.
        """
        if self._transform_applied:
            logging.warning("PEFT transform already applied. Skipping.")
            return model
        
        logging.info("Applying PEFT transformation to model...")
        self._apply_transform_recursive(model)
        self._transform_applied = True
        logging.info("PEFT transformation completed.")
        return model
    
    def apply_manually(self, model: nn.Module) -> nn.Module:
        """
        Apply PEFT transformation manually (same as __call__ but more explicit).
        
        Use this when you want to apply PEFT before setting up the optimizer.
        
        Args:
            model: The model to apply PEFT to.
        
        Returns:
            The model with PEFT applied.
        """
        return self(model)
    
    def apply_transform(self, trainer: pl.Trainer):
        """
        Lightning callback method to apply PEFT transformation.
        
        This is called automatically by ModelTransform when training starts.
        It applies the PEFT transformation and then freezes the base model.
        
        NOTE: If PEFT was already applied manually (before optimizer setup),
        this method will skip re-application to avoid double transformation.
        
        Args:
            trainer: PyTorch Lightning trainer instance.
        """
        # Check if already applied (e.g., applied manually before optimizer setup)
        if self._transform_applied:
            logging.info("PEFT transformation already applied. Skipping re-application.")
            # Just ensure base model is frozen
            if hasattr(trainer, 'model') and trainer.model is not None:
                trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
                logging.info(f"Trainable parameters: {trainable:,} (should be LoRA adapters only)")
            return
        
        # Apply the transformation
        super().apply_transform(trainer)
        
        # Freeze base model parameters (only adapter parameters will be trainable)
        if hasattr(trainer, 'model') and trainer.model is not None:
            logging.info("Freezing base model parameters...")
            trainable_before = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
            self.freeze_base_model(trainer.model)
            trainable_after = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
            logging.info(f"Trainable parameters: {trainable_before:,} -> {trainable_after:,}")
    
    def _apply_transform_recursive(self, module: nn.Module, prefix: str = ""):
        """
        Recursively apply transform to all modules.
        
        Args:
            module: The module to process.
            prefix: The prefix for the module name.
        """
        for name, child in list(module.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            
            # Try to transform the child module
            transformed = self.transform(child, name=name, prefix=prefix)
            
            # If transformation returned a different module, replace it
            if transformed is not child:
                setattr(module, name, transformed)
                logging.debug(f"Transformed module: {full_name}")
            
            # Always recursively process children (even if this module was transformed)
            # This allows matching nested patterns
            self._apply_transform_recursive(child, prefix=full_name)
    
    def freeze_base_model(self, model: nn.Module):
        """
        Freeze all parameters in the base model, keeping only adapter parameters trainable.
        
        Args:
            model: The model to freeze.
        """
        total_params = 0
        trainable_params = 0
        
        for name, param in model.named_parameters():
            total_params += param.numel()
            # Only adapter parameters should be trainable
            if self._is_adapter_param(name):
                param.requires_grad = True
                trainable_params += param.numel()
            else:
                param.requires_grad = False
        
        logging.info(f"Frozen base model parameters.")
        logging.info(f"Total parameters: {total_params:,}")
        logging.info(f"Trainable parameters: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")
        
        return trainable_params, total_params
    
    def _is_adapter_param(self, param_name: str) -> bool:
        """
        Check if a parameter name belongs to an adapter.
        
        Args:
            param_name: The parameter name to check.
        
        Returns:
            True if the parameter is part of an adapter.
        """
        # Default implementation: check for common adapter patterns
        adapter_patterns = ['lora_A', 'lora_B', 'adapter', 'peft']
        return any(pattern in param_name for pattern in adapter_patterns)
    
    def get_adapter_params(self, model: nn.Module) -> dict:
        """
        Get all adapter parameters from the model.
        
        Args:
            model: The model to extract adapter parameters from.
        
        Returns:
            Dictionary of adapter parameter names to tensors.
        """
        adapter_params = {}
        for name, param in model.named_parameters():
            if self._is_adapter_param(name):
                adapter_params[name] = param
        return adapter_params


class AdapterWrapper(nn.Module):
    """
    Base class for wrapping modules with adapters.
    
    This class provides a common interface for adapter wrappers that add
    adapter functionality to existing modules while preserving the original
    module's structure and behavior.
    
    Example:
        class MyAdapterWrapper(AdapterWrapper):
            def forward(self, x):
                base_output = self.to_wrap(x)
                adapter_output = self.adapter(x)
                return base_output + adapter_output
    """
    
    def __init__(self, to_wrap: nn.Module, adapter: nn.Module):
        """
        Initialize the adapter wrapper.
        
        Args:
            to_wrap: The original module to wrap.
            adapter: The adapter module to add.
        """
        super().__init__()
        self.to_wrap = to_wrap
        self.adapter = adapter
    
    def forward(self, *args, **kwargs):
        """
        Forward pass combining base module and adapter outputs.
        
        This method should be overridden by subclasses to define how
        the base module output and adapter output are combined.
        
        Args:
            *args: Positional arguments for the base module.
            **kwargs: Keyword arguments for the base module.
        
        Returns:
            Combined output of base module and adapter.
        """
        raise NotImplementedError("Subclasses must implement forward method.")

