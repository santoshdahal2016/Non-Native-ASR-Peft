"""
NeMo ASR PEFT (Parameter-Efficient Fine-Tuning) Module

This module provides PEFT support for ASR models, similar to NeMo's LLM PEFT implementation.
Includes PyTorch Lightning integration for automatic PEFT application during training.
"""

from nemo_asr_peft.lora import LoRA, LoRALinear
from nemo_asr_peft.module_matcher import ModuleMatcher
from nemo_asr_peft.peft_base import PEFT, AdapterWrapper
from nemo_asr_peft.model_transform import ModelTransform
from nemo_asr_peft.api import apply_peft_to_model, save_adapter, load_adapter, merge_lora_weights

__all__ = [
    "PEFT",
    "AdapterWrapper",
    "LoRA",
    "LoRALinear",
    "ModuleMatcher",
    "ModelTransform",
    "apply_peft_to_model",
    "save_adapter",
    "load_adapter",
    "merge_lora_weights",
]

