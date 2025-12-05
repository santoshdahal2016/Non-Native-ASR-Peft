"""
LoRA (Low-Rank Adaptation) implementation for ASR models.

This module provides LoRA adapters for ASR models, similar to NeMo's LLM LoRA implementation.
"""

import math
from dataclasses import dataclass, field
from typing import Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from nemo_asr_peft.module_matcher import ModuleMatcher
from nemo_asr_peft.peft_base import PEFT, AdapterWrapper
from nemo_asr_peft.model_transform import ModelTransform
from nemo.utils import logging


class LoRALinear(AdapterWrapper):
    """
    LoRA adapter wrapper for linear layers in ASR models.
    
    This wrapper adds LoRA (Low-Rank Adaptation) to a linear layer by:
    1. Freezing the original linear layer weights
    2. Adding two low-rank matrices (lora_A and lora_B)
    3. Computing output as: output = W(x) + (B @ A)(x) * (alpha / rank)
    
    Args:
        to_wrap: The original linear layer to wrap.
        adapter: The LoRA adapter module (contains lora_A and lora_B).
    """
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: base output + LoRA output.
        
        Args:
            x: Input tensor.
        
        Returns:
            Combined output tensor.
        """
        # Base linear output
        base_output = self.to_wrap(x)
        
        # LoRA output: x @ A^T @ B^T * scale
        lora_output = self.adapter(x)
        
        return base_output + lora_output


class LinearLoRAAdapter(nn.Module):
    """
    LoRA adapter module for a linear layer.
    
    Implements the low-rank adaptation: W' = W + (B @ A) * (alpha / rank)
    where A and B are low-rank matrices.
    
    Args:
        in_features: Input feature dimension.
        out_features: Output feature dimension.
        rank: LoRA rank (dimension of low-rank space).
        alpha: LoRA alpha (scaling factor).
        dropout: Dropout rate.
        dropout_position: Where to apply dropout ('pre' or 'post').
        lora_A_init_method: Initialization method for lora_A ('xavier' or 'kaiming').
        lora_B_init_method: Initialization method for lora_B ('zero').
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 8,
        alpha: int = 16,
        dropout: float = 0.0,
        dropout_position: Literal['pre', 'post'] = 'pre',
        lora_A_init_method: str = 'xavier',
        lora_B_init_method: str = 'zero',
    ):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank if rank > 0 else 0.0
        self.dropout_position = dropout_position
        
        # LoRA A: [rank, in_features] - down-projection
        # Use nn.Linear for proper handling of batched inputs
        self.lora_A = nn.Linear(in_features, rank, bias=False)
        
        # LoRA B: [out_features, rank] - up-projection
        self.lora_B = nn.Linear(rank, out_features, bias=False)
        
        # Initialize LoRA matrices
        self._init_lora_weights(lora_A_init_method, lora_B_init_method)
        
        # Dropout
        if dropout > 0:
            self.dropout = nn.Dropout(dropout)
        else:
            self.dropout = nn.Identity()
    
    def _init_lora_weights(self, lora_A_init: str, lora_B_init: str):
        """Initialize LoRA weight matrices."""
        # Initialize lora_A weight (nn.Linear stores weight as [out_features, in_features])
        if lora_A_init == 'xavier':
            nn.init.xavier_uniform_(self.lora_A.weight)
        elif lora_A_init == 'kaiming':
            nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        else:
            raise ValueError(f"Unknown lora_A_init_method: {lora_A_init}")
        
        # Initialize lora_B weight (typically zero)
        if lora_B_init == 'zero':
            nn.init.zeros_(self.lora_B.weight)
        else:
            raise ValueError(f"Unknown lora_B_init_method: {lora_B_init}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: x @ A^T @ B^T * scale
        
        Args:
            x: Input tensor of shape [..., in_features]
        
        Returns:
            LoRA output tensor of shape [..., out_features]
        """
        # Apply dropout if pre-position
        if self.dropout_position == 'pre':
            x = self.dropout(x)
        
        # LoRA computation: x @ A^T @ B^T
        # x: [..., in_features] - can be [batch, seq, in_features] or [batch*seq, in_features]
        # lora_A: nn.Linear(in_features, rank) with weight [rank, in_features]
        #   -> lora_A(x) computes x @ weight.T = x @ [in_features, rank] = [..., rank]
        # lora_B: nn.Linear(rank, out_features) with weight [out_features, rank]
        #   -> lora_B(lora_A(x)) computes [..., rank] @ [rank, out_features] = [..., out_features]
        lora_output = self.lora_A(x)  # x @ A^T -> [..., rank]
        lora_output = self.lora_B(lora_output)  # (x @ A^T) @ B^T -> [..., out_features]
        
        # Scale
        lora_output = lora_output * self.scale
        
        # Apply dropout if post-position
        if self.dropout_position == 'post':
            lora_output = self.dropout(lora_output)
        
        return lora_output


@dataclass
class LoRA(PEFT, ModuleMatcher):
    """
    LoRA (Low-Rank Adaptation) for ASR models.
    
    Implements LoRA for parameter-efficient fine-tuning of ASR models.
    Similar to NeMo's LLM LoRA but adapted for ASR model architectures.
    
    Args:
        target_modules: List of module names/patterns to apply LoRA to.
                       Defaults to attention modules: ['linear_v', 'linear_q', 'linear_k', 'linear_proj']
                       Supports wildcards (e.g., '*.layers.6.*.linear_v').
        exclude_modules: List of module names/patterns to exclude from LoRA.
        dim: LoRA rank (dimension of low-rank matrices). Defaults to 8.
        alpha: LoRA alpha (scaling factor). Defaults to 16.
        dropout: Dropout rate for LoRA. Defaults to 0.0.
        dropout_position: Where to apply dropout ('pre' or 'post'). Defaults to 'pre'.
        lora_A_init_method: Initialization method for lora_A ('xavier' or 'kaiming'). Defaults to 'xavier'.
        lora_B_init_method: Initialization method for lora_B. Defaults to 'zero'.
    
    Example:
        >>> from nemo_asr_peft import LoRA
        >>> from nemo.collections.asr.models import ASRModel
        >>> 
        >>> # Create LoRA configuration
        >>> lora = LoRA(
        ...     target_modules=['*.layers.[6-7].*.linear_v'],
        ...     dim=8,
        ...     alpha=16
        ... )
        >>> 
        >>> # Load model
        >>> model = ASRModel.restore_from('model.nemo')
        >>> 
        >>> # Apply LoRA
        >>> lora(model)
        >>> 
        >>> # Freeze base model
        >>> lora.freeze_base_model(model)
    """
    
    # Redefine target_modules here to override ModuleMatcher's default
    # Due to dataclass MRO, ModuleMatcher's field (empty list) can override this.
    # We'll fix it in __post_init__
    target_modules: list[str] = field(
        default_factory=lambda: ['linear_v', 'linear_q', 'linear_k', 'linear_proj']
    )
    exclude_modules: list[str] = field(default_factory=list)
    dim: int = 8
    alpha: int = 16
    dropout: float = 0.0
    dropout_position: Literal['pre', 'post'] = 'pre'
    lora_A_init_method: str = 'xavier'
    lora_B_init_method: str = 'zero'
    
    def __post_init__(self):
        """Initialize parent classes after dataclass initialization."""
        # Initialize PEFT (which will initialize ModelTransform and set _transform_applied)
        PEFT.__init__(self)
    
    def transform(
        self, 
        module: nn.Module, 
        name: Optional[str] = None, 
        prefix: Optional[str] = None
    ) -> nn.Module:
        """
        Apply LoRA to a specific module if it matches the target criteria.
        
        Args:
            module: The module to potentially transform.
            name: The module's name.
            prefix: Prefix for the module name.
        
        Returns:
            The transformed module (LoRALinear wrapper) or original module.
        """
        # Check if module matches target criteria
        match_result = self.match(module, name, prefix)
        
        if match_result is None:
            return module
        
        match_pattern, full_name = match_result
        
        # Only apply to Linear layers
        if not isinstance(module, nn.Linear):
            return module
        
        # Check if already wrapped
        if isinstance(module, LoRALinear):
            logging.debug(f"Module {full_name} already has LoRA applied. Skipping.")
            return module
        
        # Create LoRA adapter
        adapter = LinearLoRAAdapter(
            in_features=module.in_features,
            out_features=module.out_features,
            rank=self.dim,
            alpha=self.alpha,
            dropout=self.dropout,
            dropout_position=self.dropout_position,
            lora_A_init_method=self.lora_A_init_method,
            lora_B_init_method=self.lora_B_init_method,
        )
        
        # Move adapter to same device as the module
        device = next(module.parameters()).device
        adapter = adapter.to(device)
        
        # Freeze original linear layer weights
        for param in module.parameters():
            param.requires_grad = False
        
        # Wrap with LoRA
        lora_wrapped = LoRALinear(module, adapter)
        
        logging.info(
            f"Applied LoRA to: {full_name} "
            f"(shape: {module.in_features}x{module.out_features}, "
            f"rank={self.dim}, alpha={self.alpha})"
        )
        
        return lora_wrapped

