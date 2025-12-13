"""
MoPE-LoRA (Mixture-of-Phonetic-Experts Low-Rank Adaptation)

An efficient accent-adaptation approach for ASR models. It inserts multiple low-rank 
LoRA adapters ("experts") into the Conformer encoder, each specializing in different 
phonetic or phoneme-like groups. A learnable gating network dynamically routes each 
audio frame to the most relevant expert. Sparsity and load-balance losses encourage 
each frame to select a few experts while ensuring all experts are trained.

This enables the model to adapt to non-native accents without requiring phoneme labels, 
while keeping the majority of the base model frozen for efficiency.

Usage:
    python mope_lora.py \
        --model_path /path/to/model.nemo \
        --train_manifest /path/to/train_manifest.json \
        --val_manifest /path/to/val_manifest.json \
        --num_experts 4 \
        --top_k 2 \
        --lora_rank 8 \
        --target_modules "*.layers.[6-8].*.linear_v" "*.layers.[6-8].*.linear_q" \
        --max_epochs 50 \
        --use_wandb
"""

import argparse
import math
import os
import sys
from dataclasses import dataclass, field
from typing import List, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning.pytorch as pl
from omegaconf import OmegaConf
from hydra.utils import instantiate

# Add project paths
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
current_dir = os.path.dirname(os.path.abspath(__file__))
layerwise_lora_dir = os.path.join(os.path.dirname(current_dir), 'layerwise_lora_adaptation')
sys.path.insert(0, project_root)
sys.path.insert(0, current_dir)
sys.path.insert(0, layerwise_lora_dir)

from nemo.collections.asr.models import ASRModel
from nemo.utils import logging
from nemo.utils.exp_manager import exp_manager
from nemo.utils.trainer_utils import resolve_trainer_cfg

from nemo_asr_peft.module_matcher import ModuleMatcher, wildcard_match
from nemo_asr_peft.peft_base import PEFT, AdapterWrapper
from nemo_asr_peft.model_transform import ModelTransform


# =============================================================================
# Expert LoRA Adapter (Single Expert)
# =============================================================================

class ExpertLoRAAdapter(nn.Module):
    """
    A single LoRA expert adapter.
    
    Implements: W' = W + (B @ A) * (alpha / rank)
    
    Args:
        in_features: Input dimension.
        out_features: Output dimension.
        rank: LoRA rank (low-rank dimension).
        alpha: LoRA scaling factor.
        dropout: Dropout rate.
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 8,
        alpha: int = 16,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank if rank > 0 else 0.0
        
        # LoRA A: down-projection [in_features -> rank]
        self.lora_A = nn.Linear(in_features, rank, bias=False)
        # LoRA B: up-projection [rank -> out_features]
        self.lora_B = nn.Linear(rank, out_features, bias=False)
        
        # Dropout
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize LoRA weights - A with Xavier, B with zeros."""
        nn.init.xavier_uniform_(self.lora_A.weight)
        nn.init.zeros_(self.lora_B.weight)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: x -> A -> B -> scale
        
        Args:
            x: Input tensor [..., in_features]
        
        Returns:
            LoRA output [..., out_features]
        """
        x = self.dropout(x)
        return self.lora_B(self.lora_A(x)) * self.scale


# =============================================================================
# Gating Network (Router) - Improved Version
# =============================================================================

class GatingNetwork(nn.Module):
    """
    Improved gating network that routes input frames to experts.
    
    Key improvements over basic MoE gating:
    1. Deeper network with layer normalization for stable training
    2. Temperature-scaled softmax for sharper routing decisions
    3. Jitter noise during training for better exploration
    4. Optional auxiliary input (e.g., acoustic features)
    
    Args:
        input_dim: Input feature dimension.
        num_experts: Number of experts.
        hidden_dim: Hidden dimension for gating MLP (if None, uses input_dim // 2).
        top_k: Number of experts to select per frame.
        noise_std: Standard deviation of noise added during training.
        temperature: Temperature for softmax (lower = sharper routing).
        use_layer_norm: Whether to use layer normalization.
    """
    
    def __init__(
        self,
        input_dim: int,
        num_experts: int,
        hidden_dim: Optional[int] = None,
        top_k: int = 2,
        noise_std: float = 0.1,
        temperature: float = 1.0,
        use_layer_norm: bool = True,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = min(top_k, num_experts)
        self.noise_std = noise_std
        self.temperature = temperature
        
        hidden_dim = hidden_dim or max(input_dim // 2, 64)
        
        # Improved gating MLP with layer norm for stable training
        layers = []
        
        # First layer
        layers.append(nn.Linear(input_dim, hidden_dim))
        if use_layer_norm:
            layers.append(nn.LayerNorm(hidden_dim))
        layers.append(nn.GELU())  # GELU works better than ReLU for gating
        layers.append(nn.Dropout(0.1))
        
        # Second hidden layer for more expressive gating
        layers.append(nn.Linear(hidden_dim, hidden_dim // 2))
        if use_layer_norm:
            layers.append(nn.LayerNorm(hidden_dim // 2))
        layers.append(nn.GELU())
        
        # Output layer
        layers.append(nn.Linear(hidden_dim // 2, num_experts))
        
        self.gate = nn.Sequential(*layers)
        
        # Initialize output layer for balanced initial routing with slight diversity
        nn.init.orthogonal_(self.gate[-1].weight, gain=0.5)
        # Small bias to break symmetry
        nn.init.uniform_(self.gate[-1].bias, -0.1, 0.1)
    
    def forward(
        self, 
        x: torch.Tensor,
        training: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute routing probabilities and select top-k experts.
        
        Args:
            x: Input tensor [batch, seq_len, input_dim]
            training: Whether in training mode (adds noise).
        
        Returns:
            router_probs: Full routing probabilities [batch, seq_len, num_experts]
            top_k_indices: Selected expert indices [batch, seq_len, top_k]
            top_k_weights: Weights for selected experts [batch, seq_len, top_k]
        """
        # Compute logits [batch, seq_len, num_experts]
        logits = self.gate(x)
        
        # Apply temperature scaling
        logits = logits / self.temperature
        
        # Add jitter noise during training for exploration
        # Use load-balanced noise (more noise for less-used experts)
        if training and self.noise_std > 0:
            noise = torch.randn_like(logits) * self.noise_std
            logits = logits + noise
        
        # Full routing probabilities (for auxiliary losses)
        router_probs = F.softmax(logits, dim=-1)
        
        # Select top-k experts
        top_k_logits, top_k_indices = torch.topk(logits, self.top_k, dim=-1)
        
        # Compute weights for selected experts (softmax over selected only)
        # Use original temperature here too for consistency
        top_k_weights = F.softmax(top_k_logits, dim=-1)
        
        return router_probs, top_k_indices, top_k_weights


# =============================================================================
# MoPE-LoRA Linear Layer (Mixture of Expert LoRA)
# =============================================================================

class MoPELoRALinear(AdapterWrapper):
    """
    Mixture-of-Phonetic-Experts LoRA wrapper for linear layers.
    
    Combines multiple LoRA experts with a gating network that routes
    each input frame to the most relevant experts.
    
    Output = Base(x) + sum_k(gate_k * Expert_k(x))
    
    Args:
        to_wrap: Original linear layer to wrap.
        experts: List of ExpertLoRAAdapter modules.
        gate: GatingNetwork for routing.
    """
    
    def __init__(
        self,
        to_wrap: nn.Module,
        experts: nn.ModuleList,
        gate: GatingNetwork,
    ):
        # Initialize with dummy adapter (we use experts instead)
        super().__init__(to_wrap, nn.Identity())
        self.experts = experts
        self.gate = gate
        self.num_experts = len(experts)
        
        # Store auxiliary loss info
        self._router_probs = None
        self._expert_assignments = None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with mixture-of-experts routing.
        
        Args:
            x: Input tensor [batch, seq_len, in_features] or [batch*seq_len, in_features]
        
        Returns:
            Output tensor [batch, seq_len, out_features] or [batch*seq_len, out_features]
        """
        # Base linear output
        base_output = self.to_wrap(x)
        
        # Handle different input shapes
        input_shape = x.shape
        if len(input_shape) == 2:
            # [batch*seq_len, in_features] -> [1, batch*seq_len, in_features]
            x_3d = x.unsqueeze(0)
        else:
            x_3d = x  # [batch, seq_len, in_features]
        
        # Get routing weights
        router_probs, top_k_indices, top_k_weights = self.gate(
            x_3d, training=self.training
        )
        
        # Store for auxiliary losses
        self._router_probs = router_probs
        self._expert_assignments = top_k_indices
        
        # Compute expert outputs
        # Shape: [batch, seq_len, top_k, out_features]
        batch_size, seq_len, _ = x_3d.shape
        out_features = base_output.shape[-1]
        
        # Efficient batched expert computation
        expert_outputs = torch.zeros(
            batch_size, seq_len, self.gate.top_k, out_features,
            device=x.device, dtype=x.dtype
        )
        
        # Compute outputs for each selected expert
        for k in range(self.gate.top_k):
            # Get expert indices for this slot [batch, seq_len]
            expert_idx = top_k_indices[:, :, k]
            
            # Compute output for each expert that appears
            for e in range(self.num_experts):
                # Mask for frames routed to expert e at slot k
                mask = (expert_idx == e)  # [batch, seq_len]
                if mask.any():
                    # Get inputs for this expert
                    masked_x = x_3d[mask]  # [num_selected, in_features]
                    # Compute expert output
                    exp_out = self.experts[e](masked_x)  # [num_selected, out_features]
                    # Place in output tensor
                    expert_outputs[:, :, k, :][mask] = exp_out
        
        # Weight expert outputs by routing weights [batch, seq_len, top_k, 1]
        weighted_outputs = expert_outputs * top_k_weights.unsqueeze(-1)
        
        # Sum over experts [batch, seq_len, out_features]
        moe_output = weighted_outputs.sum(dim=2)
        
        # Reshape back if needed
        if len(input_shape) == 2:
            moe_output = moe_output.squeeze(0)  # [batch*seq_len, out_features]
        
        return base_output + moe_output
    
    def get_routing_stats(self) -> dict:
        """Get routing statistics for monitoring."""
        if self._router_probs is None:
            return {}
        
        probs = self._router_probs.detach()
        assignments = self._expert_assignments.detach()
        
        # Expert load: fraction of frames assigned to each expert
        expert_counts = torch.zeros(self.num_experts, device=probs.device)
        for e in range(self.num_experts):
            expert_counts[e] = (assignments == e).sum().float()
        total_assignments = assignments.numel()
        expert_load = expert_counts / total_assignments
        
        return {
            'expert_load': expert_load,
            'max_prob': probs.max().item(),
            'entropy': -(probs * (probs + 1e-8).log()).sum(dim=-1).mean().item(),
        }


# =============================================================================
# Auxiliary Losses for MoPE-LoRA - Improved Version
# =============================================================================

class MoPEAuxiliaryLoss(nn.Module):
    """
    Improved auxiliary losses for MoPE-LoRA training.
    
    Includes:
    1. Load balance loss: Soft version using router probs * tokens processed
    2. Router z-loss: Prevents router logits from growing too large
    3. Expert diversity loss: Encourages experts to learn different representations
    
    Based on Switch Transformer and GShard papers.
    
    Args:
        load_balance_weight: Weight for load balance loss.
        router_z_weight: Weight for router z-loss (stabilizes training).
        diversity_weight: Weight for expert diversity loss.
        num_experts: Number of experts.
    """
    
    def __init__(
        self,
        load_balance_weight: float = 0.01,
        router_z_weight: float = 0.001,
        diversity_weight: float = 0.01,
        num_experts: int = 4,
    ):
        super().__init__()
        self.load_balance_weight = load_balance_weight
        self.router_z_weight = router_z_weight
        self.diversity_weight = diversity_weight
        self.num_experts = num_experts
    
    def forward(self, mope_modules: List[MoPELoRALinear]) -> torch.Tensor:
        """
        Compute auxiliary losses from all MoPE-LoRA modules.
        
        Args:
            mope_modules: List of MoPELoRALinear modules.
        
        Returns:
            Combined auxiliary loss.
        """
        if not mope_modules:
            return torch.tensor(0.0)
        
        total_load_balance_loss = 0.0
        total_router_z_loss = 0.0
        total_diversity_loss = 0.0
        num_modules = 0
        device = None
        
        for module in mope_modules:
            if module._router_probs is None:
                continue
            
            router_probs = module._router_probs  # [batch, seq_len, num_experts]
            device = router_probs.device
            batch_size, seq_len, _ = router_probs.shape
            
            # ============================================
            # 1. Load Balance Loss (Switch Transformer style)
            # ============================================
            # f_i = fraction of tokens dispatched to expert i
            # P_i = fraction of router probability allocated to expert i
            # Loss = num_experts * sum(f_i * P_i)
            # This encourages both balanced assignment AND balanced probabilities
            
            # Compute assignment fractions from actual routing
            assignments = module._expert_assignments  # [batch, seq_len, top_k]
            expert_mask = F.one_hot(assignments, self.num_experts).float()  # [batch, seq_len, top_k, num_experts]
            expert_mask = expert_mask.sum(dim=2)  # [batch, seq_len, num_experts]
            f_i = expert_mask.mean(dim=(0, 1))  # [num_experts] - fraction of tokens per expert
            
            # Mean probability per expert
            P_i = router_probs.mean(dim=(0, 1))  # [num_experts]
            
            # Load balance loss
            load_balance_loss = self.num_experts * (f_i * P_i).sum()
            
            # ============================================
            # 2. Router Z-Loss (prevents logit explosion)
            # ============================================
            # Penalize large router logits for numerical stability
            # Approximate by penalizing very confident routing
            max_probs = router_probs.max(dim=-1)[0]  # [batch, seq_len]
            router_z_loss = (max_probs ** 2).mean()
            
            # ============================================
            # 3. Expert Diversity Loss
            # ============================================
            # Encourage different routing patterns across sequence positions
            # Penalize if all positions route to the same experts
            # Use variance of expert assignments across sequence
            prob_variance = router_probs.var(dim=1).mean()  # Variance across seq_len
            # Higher variance = more diverse routing = good
            # We minimize negative variance (to maximize it)
            diversity_loss = -prob_variance
            
            total_load_balance_loss += load_balance_loss
            total_router_z_loss += router_z_loss
            total_diversity_loss += diversity_loss
            num_modules += 1
        
        if num_modules == 0:
            return torch.tensor(0.0, device=device if device else 'cpu')
        
        # Average over modules
        avg_load_balance = total_load_balance_loss / num_modules
        avg_router_z = total_router_z_loss / num_modules
        avg_diversity = total_diversity_loss / num_modules
        
        total_loss = (
            self.load_balance_weight * avg_load_balance +
            self.router_z_weight * avg_router_z +
            self.diversity_weight * avg_diversity
        )
        
        return total_loss
    
    def compute_expert_orthogonality_loss(self, mope_modules: List[MoPELoRALinear]) -> torch.Tensor:
        """
        Compute orthogonality loss to encourage expert differentiation.
        
        Penalizes similarity between expert weight matrices.
        
        Args:
            mope_modules: List of MoPELoRALinear modules.
        
        Returns:
            Orthogonality loss.
        """
        if not mope_modules:
            return torch.tensor(0.0)
        
        total_ortho_loss = 0.0
        num_pairs = 0
        
        for module in mope_modules:
            experts = module.experts
            n_experts = len(experts)
            
            # Compare each pair of experts
            for i in range(n_experts):
                for j in range(i + 1, n_experts):
                    # Get flattened weight vectors for lora_B (output projection)
                    w_i = experts[i].lora_B.weight.view(-1)
                    w_j = experts[j].lora_B.weight.view(-1)
                    
                    # Cosine similarity (we want this to be low)
                    cos_sim = F.cosine_similarity(w_i.unsqueeze(0), w_j.unsqueeze(0))
                    total_ortho_loss += cos_sim.abs()
                    num_pairs += 1
        
        if num_pairs == 0:
            return torch.tensor(0.0)
        
        return total_ortho_loss / num_pairs


# =============================================================================
# MoPE-LoRA PEFT Class
# =============================================================================

@dataclass
class MoPELoRA(PEFT, ModuleMatcher):
    """
    MoPE-LoRA (Mixture-of-Phonetic-Experts Low-Rank Adaptation) for ASR models.
    
    Applies multiple LoRA experts to target modules with a learned gating network
    that routes each audio frame to the most relevant experts.
    
    Improvements over basic MoE:
    - Better gating network with temperature scaling
    - Expert diversity through orthogonal initialization  
    - Load balance loss from Switch Transformer
    - Router z-loss for stability
    - Expert orthogonality loss for differentiation
    
    Args:
        target_modules: List of module patterns to apply MoPE-LoRA to.
        exclude_modules: List of module patterns to exclude.
        num_experts: Number of LoRA experts per module.
        top_k: Number of experts to activate per frame.
        dim: LoRA rank for each expert.
        alpha: LoRA scaling factor.
        dropout: Dropout rate for experts.
        gate_hidden_dim: Hidden dimension for gating network.
        gate_noise_std: Noise for gating during training.
        gate_temperature: Temperature for softmax routing (lower = sharper).
        load_balance_weight: Weight for load balance auxiliary loss.
        router_z_weight: Weight for router z-loss (stability).
        diversity_weight: Weight for diversity loss.
        orthogonality_weight: Weight for expert orthogonality loss.
    
    Example:
        >>> mope_lora = MoPELoRA(
        ...     target_modules=['*.layers.[6-8].*.linear_v'],
        ...     num_experts=4,
        ...     top_k=2,
        ...     dim=8,
        ...     alpha=16,
        ... )
        >>> model = ASRModel.restore_from('model.nemo')
        >>> mope_lora(model)
        >>> mope_lora.freeze_base_model(model)
    """
    
    target_modules: List[str] = field(
        default_factory=lambda: ['linear_v', 'linear_q', 'linear_k']
    )
    exclude_modules: List[str] = field(default_factory=list)
    
    # MoPE-LoRA specific parameters
    num_experts: int = 4
    top_k: int = 2
    
    # LoRA parameters (per expert)
    dim: int = 8
    alpha: int = 16
    dropout: float = 0.0
    
    # Gating network parameters
    gate_hidden_dim: Optional[int] = None
    gate_noise_std: float = 0.1
    gate_temperature: float = 0.5  # Lower = sharper routing decisions
    
    # Auxiliary loss weights (tuned defaults)
    load_balance_weight: float = 0.01
    router_z_weight: float = 0.001
    diversity_weight: float = 0.01
    orthogonality_weight: float = 0.001
    
    def __post_init__(self):
        """Initialize parent classes."""
        PEFT.__init__(self)
        self._mope_modules: List[MoPELoRALinear] = []
        self._auxiliary_loss = MoPEAuxiliaryLoss(
            load_balance_weight=self.load_balance_weight,
            router_z_weight=self.router_z_weight,
            diversity_weight=self.diversity_weight,
            num_experts=self.num_experts,
        )
    
    def transform(
        self,
        module: nn.Module,
        name: Optional[str] = None,
        prefix: Optional[str] = None
    ) -> nn.Module:
        """
        Apply MoPE-LoRA to a specific module if it matches criteria.
        
        Args:
            module: The module to potentially transform.
            name: Module's name.
            prefix: Prefix for module name.
        
        Returns:
            Transformed module (MoPELoRALinear) or original module.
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
        if isinstance(module, MoPELoRALinear):
            logging.debug(f"Module {full_name} already has MoPE-LoRA. Skipping.")
            return module
        
        # Create expert adapters with diverse initialization
        experts = nn.ModuleList([
            ExpertLoRAAdapter(
                in_features=module.in_features,
                out_features=module.out_features,
                rank=self.dim,
                alpha=self.alpha,
                dropout=self.dropout,
            )
            for _ in range(self.num_experts)
        ])
        
        # Initialize experts with diversity - use different random seeds
        # to encourage different specializations
        self._initialize_experts_with_diversity(experts)
        
        # Create gating network with temperature
        gate = GatingNetwork(
            input_dim=module.in_features,
            num_experts=self.num_experts,
            hidden_dim=self.gate_hidden_dim,
            top_k=self.top_k,
            noise_std=self.gate_noise_std,
            temperature=self.gate_temperature,
        )
        
        # Move to same device as module
        device = next(module.parameters()).device
        experts = experts.to(device)
        gate = gate.to(device)
        
        # Freeze original linear layer
        for param in module.parameters():
            param.requires_grad = False
        
        # Create MoPE-LoRA wrapper
        mope_wrapped = MoPELoRALinear(module, experts, gate)
        
        # Track for auxiliary loss computation
        self._mope_modules.append(mope_wrapped)
        
        logging.info(
            f"Applied MoPE-LoRA to: {full_name} "
            f"(shape: {module.in_features}x{module.out_features}, "
            f"experts={self.num_experts}, top_k={self.top_k}, rank={self.dim})"
        )
        
        return mope_wrapped
    
    def _initialize_experts_with_diversity(self, experts: nn.ModuleList):
        """
        Initialize experts with diversity to encourage different specializations.
        
        Uses orthogonal initialization for lora_A and scaled random init for lora_B
        with different scales per expert.
        """
        for i, expert in enumerate(experts):
            # Different scaling factor for each expert
            scale = 1.0 + 0.1 * i
            
            # Orthogonal init for lora_A with expert-specific scale
            nn.init.orthogonal_(expert.lora_A.weight, gain=scale)
            
            # Small non-zero init for lora_B (instead of zeros) for faster learning
            # Different scale per expert to break symmetry
            nn.init.normal_(expert.lora_B.weight, mean=0, std=0.01 * (i + 1))
    
    def get_auxiliary_loss(self) -> torch.Tensor:
        """
        Compute auxiliary loss from all MoPE-LoRA modules.
        
        Returns:
            Combined auxiliary loss tensor.
        """
        base_loss = self._auxiliary_loss(self._mope_modules)
        
        # Add orthogonality loss if weight > 0
        if self.orthogonality_weight > 0:
            ortho_loss = self._auxiliary_loss.compute_expert_orthogonality_loss(self._mope_modules)
            base_loss = base_loss + self.orthogonality_weight * ortho_loss
        
        return base_loss
    
    def get_routing_stats(self) -> dict:
        """
        Get routing statistics from all MoPE-LoRA modules.
        
        Returns:
            Dictionary of routing statistics.
        """
        stats = {}
        for i, module in enumerate(self._mope_modules):
            module_stats = module.get_routing_stats()
            for key, value in module_stats.items():
                stats[f'module_{i}_{key}'] = value
        return stats
    
    def _is_adapter_param(self, param_name: str) -> bool:
        """Check if parameter belongs to an adapter or gate."""
        adapter_patterns = ['lora_A', 'lora_B', 'experts', 'gate']
        return any(pattern in param_name for pattern in adapter_patterns)


# =============================================================================
# Custom ASR Model with MoPE-LoRA Loss
# =============================================================================

class MoPELoRAASRModel(pl.LightningModule):
    """
    Wrapper for ASR model with MoPE-LoRA auxiliary loss integration.
    
    This wrapper adds the auxiliary loss to the training loss automatically.
    """
    
    def __init__(self, asr_model: ASRModel, mope_lora: MoPELoRA):
        super().__init__()
        self.asr_model = asr_model
        self.mope_lora = mope_lora
    
    def forward(self, *args, **kwargs):
        return self.asr_model(*args, **kwargs)
    
    def training_step(self, batch, batch_idx):
        # Get base loss from ASR model
        loss = self.asr_model.training_step(batch, batch_idx)
        
        # Add auxiliary loss
        aux_loss = self.mope_lora.get_auxiliary_loss()
        
        if isinstance(loss, dict):
            loss['loss'] = loss.get('loss', 0) + aux_loss
            loss['aux_loss'] = aux_loss
        else:
            loss = loss + aux_loss
        
        # Log auxiliary loss
        self.log('aux_loss', aux_loss, prog_bar=True)
        
        return loss


# =============================================================================
# Configuration and Main Training Script
# =============================================================================

def load_config(config_path: str) -> OmegaConf:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to YAML configuration file.
    
    Returns:
        OmegaConf configuration object.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    return OmegaConf.load(config_path)


def create_training_config(cfg: OmegaConf) -> OmegaConf:
    """
    Create NeMo training configuration from loaded YAML config.
    
    Args:
        cfg: Configuration loaded from YAML file.
    
    Returns:
        OmegaConf configuration for NeMo training.
    """
    # Get values with defaults
    train_cfg = cfg.get('training', {})
    data_cfg = cfg.get('data', {})
    hardware_cfg = cfg.get('hardware', {})
    output_cfg = cfg.get('output', {})
    logging_cfg = cfg.get('logging', {})
    trainer_cfg = cfg.get('trainer', {})
    spec_aug_cfg = cfg.get('spec_augment', {})
    
    config = {
        'name': 'MoPE_LoRA_Finetuning',
        'model': {
            'sample_rate': data_cfg.get('sample_rate', 16000),
            'train_ds': {
                'manifest_filepath': cfg.train_manifest,
                'sample_rate': data_cfg.get('sample_rate', 16000),
                'batch_size': train_cfg.get('batch_size', 16),
                'shuffle': True,
                'num_workers': data_cfg.get('num_workers', 8),
                'pin_memory': data_cfg.get('pin_memory', True),
                'max_duration': data_cfg.get('max_duration', 20.0),
                'min_duration': data_cfg.get('min_duration', 0.1),
                'is_tarred': False,
            },
            'validation_ds': {
                'manifest_filepath': cfg.get('val_manifest', cfg.train_manifest) if isinstance(cfg.get('val_manifest'), str) else list(cfg.get('val_manifest', [cfg.train_manifest])),
                'sample_rate': data_cfg.get('sample_rate', 16000),
                'batch_size': train_cfg.get('batch_size', 16),
                'shuffle': False,
                'num_workers': data_cfg.get('num_workers', 8),
                'pin_memory': data_cfg.get('pin_memory', True),
            },
            'tokenizer': {
                'update_tokenizer': False,
            },
            'spec_augment': {
                '_target_': 'nemo.collections.asr.modules.SpectrogramAugmentation',
                'freq_masks': spec_aug_cfg.get('freq_masks', 2),
                'time_masks': spec_aug_cfg.get('time_masks', 10),
                'freq_width': spec_aug_cfg.get('freq_width', 27),
                'time_width': spec_aug_cfg.get('time_width', 0.05),
            },
            'optim': {
                'name': 'adamw',
                'lr': train_cfg.get('learning_rate', 1e-3),
                'betas': [0.9, 0.98],
                'weight_decay': train_cfg.get('weight_decay', 1e-3),
                'sched': {
                    'name': 'CosineAnnealing',
                    'warmup_steps': train_cfg.get('warmup_steps', None),
                    'warmup_ratio': train_cfg.get('warmup_ratio', 0.1) if train_cfg.get('warmup_steps') is None else None,
                    'min_lr': train_cfg.get('min_lr', 5e-6),
                }
            }
        },
        'trainer': {
            'devices': hardware_cfg.get('devices', -1),
            'num_nodes': hardware_cfg.get('num_nodes', 1),
            'max_epochs': train_cfg.get('max_epochs', 50),
            'max_steps': -1,
            'val_check_interval': trainer_cfg.get('val_check_interval', 1.0),
            'accelerator': 'auto',
            'accumulate_grad_batches': train_cfg.get('accumulate_grad_batches', 1),
            'gradient_clip_val': train_cfg.get('gradient_clip_val', 0.0),
            'precision': hardware_cfg.get('precision', '32'),
            'log_every_n_steps': logging_cfg.get('log_every_n_steps', 10),
            'enable_progress_bar': trainer_cfg.get('enable_progress_bar', True),
            'num_sanity_val_steps': trainer_cfg.get('num_sanity_val_steps', 0),
            'check_val_every_n_epoch': trainer_cfg.get('check_val_every_n_epoch', 1),
            'sync_batchnorm': hardware_cfg.get('sync_batchnorm', True),
            'enable_checkpointing': False,
            'logger': False,
            'benchmark': trainer_cfg.get('benchmark', False),
        },
        'exp_manager': {
            'exp_dir': output_cfg.get('output_dir', './mope_lora_experiments'),
            'name': output_cfg.get('experiment_name', 'mope_lora'),
            'create_tensorboard_logger': logging_cfg.get('create_tensorboard_logger', True),
            'create_checkpoint_callback': True,
            'checkpoint_callback_params': {
                'monitor': output_cfg.get('monitor_metric', 'val_wer'),
                'mode': output_cfg.get('monitor_mode', 'min'),
                'save_top_k': output_cfg.get('save_top_k', 5),
                'always_save_nemo': output_cfg.get('always_save_nemo', True),
            },
            'resume_if_exists': output_cfg.get('resume', False),
            'resume_ignore_no_checkpoint': False,
            'create_wandb_logger': logging_cfg.get('use_wandb', False),
            'wandb_logger_kwargs': {
                'name': output_cfg.get('experiment_name', 'mope_lora'),
                'project': logging_cfg.get('wandb_project', 'mope_lora_asr'),
            } if logging_cfg.get('use_wandb', False) else {},
        }
    }
    
    return OmegaConf.create(config)


def create_mope_lora_from_config(cfg: OmegaConf) -> MoPELoRA:
    """
    Create MoPE-LoRA instance from configuration.
    
    Args:
        cfg: Configuration loaded from YAML file.
    
    Returns:
        Configured MoPELoRA instance.
    """
    mope_cfg = cfg.get('mope_lora', {})
    lora_cfg = mope_cfg.get('lora', {})
    gating_cfg = mope_cfg.get('gating', {})
    aux_loss_cfg = mope_cfg.get('auxiliary_loss', {})
    
    return MoPELoRA(
        target_modules=list(mope_cfg.get('target_modules', ['linear_v', 'linear_q', 'linear_k'])),
        exclude_modules=list(mope_cfg.get('exclude_modules', [])),
        num_experts=mope_cfg.get('num_experts', 4),
        top_k=mope_cfg.get('top_k', 2),
        dim=lora_cfg.get('rank', 8),
        alpha=lora_cfg.get('alpha', 16),
        dropout=lora_cfg.get('dropout', 0.0),
        gate_hidden_dim=gating_cfg.get('hidden_dim', None),
        gate_noise_std=gating_cfg.get('noise_std', 0.1),
        gate_temperature=gating_cfg.get('temperature', 0.5),
        load_balance_weight=aux_loss_cfg.get('load_balance_weight', 0.01),
        router_z_weight=aux_loss_cfg.get('router_z_weight', 0.001),
        diversity_weight=aux_loss_cfg.get('diversity_weight', 0.01),
        orthogonality_weight=aux_loss_cfg.get('orthogonality_weight', 0.001),
    )


def main():
    parser = argparse.ArgumentParser(
        description='Finetune NeMo Conformer CTC with MoPE-LoRA (Mixture-of-Phonetic-Experts)'
    )
    
    # Config file (primary way to configure)
    parser.add_argument(
        '--config', '-c',
        type=str,
        default=None,
        help='Path to YAML configuration file. If provided, other arguments override config values.'
    )
    
    # Model and data paths (can override config)
    parser.add_argument('--model_path', type=str, default=None, help='Path to .nemo model')
    parser.add_argument('--train_manifest', type=str, default=None, help='Training manifest (JSONL)')
    parser.add_argument('--val_manifest', type=str, default=None, help='Validation manifest')
    
    # MoPE-LoRA configuration overrides
    parser.add_argument('--num_experts', type=int, default=None, help='Number of LoRA experts')
    parser.add_argument('--top_k', type=int, default=None, help='Top-k experts per frame')
    parser.add_argument('--target_modules', type=str, nargs='+', default=None,
                        help='Module patterns to apply MoPE-LoRA')
    parser.add_argument('--lora_rank', type=int, default=None, help='LoRA rank per expert')
    parser.add_argument('--lora_alpha', type=int, default=None, help='LoRA alpha')
    
    # Training hyperparameters overrides
    parser.add_argument('--max_epochs', type=int, default=None, help='Max epochs')
    parser.add_argument('--batch_size', type=int, default=None, help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=None, help='Learning rate')
    
    # Hardware configuration overrides
    parser.add_argument('--devices', type=int, default=None, help='GPUs (-1 for all)')
    parser.add_argument('--precision', type=str, default=None, choices=['16', '32', 'bf16'])
    
    # Output configuration overrides
    parser.add_argument('--output_dir', type=str, default=None, help='Output dir')
    parser.add_argument('--experiment_name', type=str, default=None, help='Experiment name')
    
    # Logging overrides
    parser.add_argument('--use_wandb', action='store_true', default=None, help='Use W&B')
    parser.add_argument('--wandb_project', type=str, default=None, help='W&B project')
    
    args = parser.parse_args()
    
    # Load configuration
    if args.config:
        logging.info(f'Loading configuration from: {args.config}')
        cfg = load_config(args.config)
    else:
        # Use default config path
        default_config = os.path.join(os.path.dirname(__file__), 'mope_lora_config.yaml')
        if os.path.exists(default_config):
            logging.info(f'Loading default configuration from: {default_config}')
            cfg = load_config(default_config)
        else:
            raise ValueError("No config file provided and default config not found. Use --config to specify.")
    
    # Apply command-line overrides
    if args.model_path:
        cfg.model_path = args.model_path
    if args.train_manifest:
        cfg.train_manifest = args.train_manifest
    if args.val_manifest:
        cfg.val_manifest = args.val_manifest
    
    # MoPE-LoRA overrides
    if args.num_experts is not None:
        cfg.mope_lora.num_experts = args.num_experts
    if args.top_k is not None:
        cfg.mope_lora.top_k = args.top_k
    if args.target_modules is not None:
        cfg.mope_lora.target_modules = args.target_modules
    if args.lora_rank is not None:
        cfg.mope_lora.lora.rank = args.lora_rank
    if args.lora_alpha is not None:
        cfg.mope_lora.lora.alpha = args.lora_alpha
    
    # Training overrides
    if args.max_epochs is not None:
        cfg.training.max_epochs = args.max_epochs
    if args.batch_size is not None:
        cfg.training.batch_size = args.batch_size
    if args.learning_rate is not None:
        cfg.training.learning_rate = args.learning_rate
    
    # Hardware overrides
    if args.devices is not None:
        cfg.hardware.devices = args.devices
    if args.precision is not None:
        cfg.hardware.precision = args.precision
    
    # Output overrides
    if args.output_dir is not None:
        cfg.output.output_dir = args.output_dir
    if args.experiment_name is not None:
        cfg.output.experiment_name = args.experiment_name
    
    # Logging overrides
    if args.use_wandb is not None:
        cfg.logging.use_wandb = args.use_wandb
    if args.wandb_project is not None:
        cfg.logging.wandb_project = args.wandb_project
    
    # Validate paths
    if not os.path.exists(cfg.model_path):
        raise FileNotFoundError(f"Model not found: {cfg.model_path}")
    if not os.path.exists(cfg.train_manifest):
        raise FileNotFoundError(f"Train manifest not found: {cfg.train_manifest}")
    if cfg.get('val_manifest') and not os.path.exists(cfg.val_manifest):
        raise FileNotFoundError(f"Val manifest not found: {cfg.val_manifest}")
    
    # Create training config
    training_cfg = create_training_config(cfg)
    
    # Log configuration
    logging.info(f'Full Configuration:\n{OmegaConf.to_yaml(cfg)}')
    logging.info(f'MoPE-LoRA Configuration:')
    logging.info(f'  Target modules: {cfg.mope_lora.target_modules}')
    logging.info(f'  Num experts: {cfg.mope_lora.num_experts}, Top-k: {cfg.mope_lora.top_k}')
    logging.info(f'  LoRA rank: {cfg.mope_lora.lora.rank}, alpha: {cfg.mope_lora.lora.alpha}')
    logging.info(f'  Auxiliary loss weights: load_balance={cfg.mope_lora.auxiliary_loss.load_balance_weight}, '
                 f'router_z={cfg.mope_lora.auxiliary_loss.router_z_weight}, '
                 f'diversity={cfg.mope_lora.auxiliary_loss.diversity_weight}, '
                 f'orthogonality={cfg.mope_lora.auxiliary_loss.orthogonality_weight}')
    
    # Create MoPE-LoRA instance from config
    mope_lora = create_mope_lora_from_config(cfg)
    
    # Load model
    logging.info(f'Loading model from: {cfg.model_path}')
    asr_model = ASRModel.restore_from(restore_path=cfg.model_path)
    
    # Apply MoPE-LoRA transformation
    logging.info('Applying MoPE-LoRA transformation...')
    mope_lora(asr_model)
    
    # Freeze base model
    logging.info('Freezing base model parameters...')
    mope_lora.freeze_base_model(asr_model)
    
    # Verify transformation
    total_params = sum(p.numel() for p in asr_model.parameters())
    trainable_params = sum(p.numel() for p in asr_model.parameters() if p.requires_grad)
    logging.info(f'Parameters: {total_params:,} total, {trainable_params:,} trainable ({100*trainable_params/total_params:.2f}%)')
    
    if trainable_params == 0:
        raise RuntimeError("No trainable parameters! MoPE-LoRA may not be properly initialized.")
    
    # Store MoPE-LoRA for auxiliary loss
    asr_model.model_transform = mope_lora
    asr_model._mope_lora = mope_lora  # Store reference for loss computation
    
    # Monkey-patch training_step to add auxiliary loss
    original_training_step = asr_model.training_step
    
    def training_step_with_aux_loss(batch, batch_idx):
        result = original_training_step(batch, batch_idx)
        
        # Compute and add auxiliary loss
        aux_loss = mope_lora.get_auxiliary_loss()
        
        if isinstance(result, dict):
            result['loss'] = result.get('loss', 0) + aux_loss
            result['aux_loss'] = aux_loss.detach()
        elif isinstance(result, torch.Tensor):
            result = result + aux_loss
        
        # Log auxiliary loss and routing stats
        if hasattr(asr_model, 'log'):
            asr_model.log('train/aux_loss', aux_loss.detach(), prog_bar=True)
            
            # Log routing stats periodically
            if batch_idx % 100 == 0:
                stats = mope_lora.get_routing_stats()
                for key, value in stats.items():
                    if isinstance(value, torch.Tensor):
                        asr_model.log(f'routing/{key}', value.mean())
        
        return result
    
    asr_model.training_step = training_step_with_aux_loss
    
    # Setup trainer
    trainer = pl.Trainer(**resolve_trainer_cfg(training_cfg.trainer), callbacks=[mope_lora])
    
    # Setup experiment manager
    exp_manager(trainer, training_cfg.get("exp_manager", None))
    
    asr_model.set_trainer(trainer)
    
    # Setup data loaders
    logging.info('Setting up data loaders...')
    cfg_dict = OmegaConf.to_container(training_cfg.model, resolve=True)
    asr_model.setup_training_data(cfg_dict['train_ds'])
    asr_model.setup_multiple_validation_data(cfg_dict['validation_ds'])
    
    # Setup optimizer
    logging.info('Setting up optimizer (only MoPE-LoRA parameters will be optimized)...')
    asr_model.setup_optimization(training_cfg.model.optim)
    
    # Setup SpecAug
    if hasattr(training_cfg.model, 'spec_augment') and training_cfg.model.spec_augment is not None:
        logging.info('Setting up SpecAug...')
        asr_model.spec_augment = instantiate(training_cfg.model.spec_augment)
    
    # Start training
    logging.info('Starting MoPE-LoRA training...')
    trainer.fit(asr_model)
    
    logging.info('MoPE-LoRA training completed!')
    
    # Run test evaluation if configured
    if hasattr(cfg, 'test') and cfg.test.get('enabled', False):
        logging.info('=' * 60)
        logging.info('Running test evaluation...')
        logging.info('=' * 60)
        
        test_manifest = cfg.test.get('test_manifest')
        test_batch_size = cfg.test.get('batch_size', 16)
        
        if test_manifest and os.path.exists(test_manifest):
            from evaluate import evaluate_model
            
            # Move model to eval mode
            asr_model.eval()
            
            # Run evaluation
            wer, predictions, references = evaluate_model(
                asr_model,
                test_manifest,
                batch_size=test_batch_size
            )
            
            # Print results
            logging.info('=' * 60)
            logging.info('TEST EVALUATION RESULTS')
            logging.info('=' * 60)
            logging.info(f'Test manifest: {test_manifest}')
            logging.info(f'Number of samples: {len(predictions)}')
            logging.info(f'Word Error Rate (WER): {wer:.4f} ({wer*100:.2f}%)')
            logging.info('=' * 60)
            
            # Log to Weights & Biases
            try:
                import wandb
                if wandb.run is not None:
                    # Log test metrics
                    wandb.log({
                        'test/wer': wer,
                        'test/wer_percent': wer * 100,
                        'test/num_samples': len(predictions),
                    })
                    
                    # Log summary metrics (these appear in the run summary table)
                    wandb.run.summary['test_wer'] = wer
                    wandb.run.summary['test_wer_percent'] = wer * 100
                    wandb.run.summary['test_num_samples'] = len(predictions)
                    wandb.run.summary['test_manifest'] = test_manifest
                    
                    # Create a table with sample predictions
                    sample_table = wandb.Table(columns=['Reference', 'Hypothesis'])
                    for i in range(min(20, len(predictions))):
                        sample_table.add_data(references[i], predictions[i])
                    wandb.log({'test/sample_predictions': sample_table})
                    
                    logging.info('Test results logged to Weights & Biases')
            except ImportError:
                logging.warning('wandb not installed, skipping W&B logging')
            except Exception as e:
                logging.warning(f'Failed to log to W&B: {e}')
            
            # Show some examples
            logging.info('\nSample test predictions:')
            for i in range(min(5, len(predictions))):
                logging.info(f'  REF: {references[i]}')
                logging.info(f'  HYP: {predictions[i]}')
                logging.info('')
        else:
            logging.warning(f'Test manifest not found: {test_manifest}')


if __name__ == '__main__':
    main()