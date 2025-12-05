"""
High-level API for applying PEFT to ASR models.

This module provides convenient functions for applying PEFT methods to ASR models,
similar to NeMo's LLM PEFT API.
"""

import json
import os
from pathlib import Path
from typing import Optional, Union

import torch

from nemo.collections.asr.models import ASRModel
from nemo.utils import logging

from nemo_asr_peft.lora import LoRA
from nemo_asr_peft.peft_base import PEFT


def apply_peft_to_model(
    model: ASRModel,
    peft_method: Union[PEFT, str] = "lora",
    **peft_kwargs
) -> ASRModel:
    """
    Apply PEFT to an ASR model.
    
    Args:
        model: The ASR model to apply PEFT to.
        peft_method: PEFT method to use. Can be:
                    - "lora" (default): LoRA adaptation
                    - A PEFT instance: Direct PEFT object
        **peft_kwargs: Additional arguments for PEFT method.
    
    Returns:
        Model with PEFT applied.
    
    Example:
        >>> from nemo.collections.asr.models import ASRModel
        >>> from nemo_asr_peft import apply_peft_to_model
        >>> 
        >>> model = ASRModel.restore_from('model.nemo')
        >>> model = apply_peft_to_model(
        ...     model,
        ...     peft_method='lora',
        ...     target_modules=['*.layers.[6-7].*.linear_v'],
        ...     dim=8,
        ...     alpha=16
        ... )
    """
    # Create PEFT method if string provided
    if isinstance(peft_method, str):
        if peft_method.lower() == "lora":
            peft = LoRA(**peft_kwargs)
        else:
            raise ValueError(f"Unknown PEFT method: {peft_method}")
    else:
        peft = peft_method
    
    # Apply PEFT
    logging.info(f"Applying {peft.__class__.__name__} to model...")
    peft(model)
    
    # Freeze base model
    logging.info("Freezing base model parameters...")
    peft.freeze_base_model(model)
    
    return model


def save_adapter(
    model: ASRModel,
    output_path: Union[str, Path],
    base_model_path: Optional[Union[str, Path]] = None
) -> Path:
    """
    Save adapter weights from a model with PEFT applied.
    
    Args:
        model: Model with PEFT adapters.
        output_path: Path to save adapter weights (.pt file).
        base_model_path: Optional path to base model (for metadata).
    
    Returns:
        Path to saved adapter file.
    
    Example:
        >>> from nemo_asr_peft import save_adapter
        >>> 
        >>> save_adapter(
        ...     model,
        ...     output_path='./adapters/lora_layers_6_7.pt',
        ...     base_model_path='base_model.nemo'
        ... )
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Extract adapter parameters
    adapter_weights = {}
    metadata = {
        'adapter_modules': [],
        'total_params': 0
    }
    
    for name, param in model.named_parameters():
        if 'lora_A' in name or 'lora_B' in name:
            adapter_weights[name] = param.data.cpu().clone()
            metadata['total_params'] += param.numel()
            
            # Extract module info
            if 'lora_A' in name:
                # Parse module name: encoder.layers.6.self_attn.linear_v.lora_A
                parts = name.split('.')
                layer_idx = None
                module_name = None
                
                for i, part in enumerate(parts):
                    if part == 'layers' and i + 1 < len(parts):
                        try:
                            layer_idx = int(parts[i + 1])
                        except ValueError:
                            pass
                    if part in ['linear_v', 'linear_q', 'linear_k', 'linear_proj']:
                        module_name = part
                
                if layer_idx is not None and module_name is not None:
                    metadata['adapter_modules'].append({
                        'layer': layer_idx,
                        'module': module_name,
                        'param_name': name.replace('.lora_A', '').replace('.lora_B', '')
                    })
    
    # Remove duplicates and sort
    metadata['adapter_modules'] = sorted(
        metadata['adapter_modules'],
        key=lambda x: (x['layer'], x['module'])
    )
    
    # Save adapter data
    adapter_data = {
        'adapter_weights': adapter_weights,
        'metadata': metadata,
        'base_model_path': str(base_model_path) if base_model_path else None,
    }
    
    torch.save(adapter_data, output_path)
    
    # Save metadata as JSON
    metadata_path = output_path.with_suffix('.json')
    with open(metadata_path, 'w') as f:
        json.dump({
            'total_params': metadata['total_params'],
            'adapter_modules': metadata['adapter_modules'],
            'base_model_path': adapter_data['base_model_path'],
            'num_modules': len(metadata['adapter_modules'])
        }, f, indent=2)
    
    logging.info(f"Adapter saved to: {output_path}")
    logging.info(f"  Total parameters: {metadata['total_params']:,}")
    logging.info(f"  Number of modules: {len(metadata['adapter_modules'])}")
    logging.info(f"  Metadata saved to: {metadata_path}")
    
    return output_path


def load_adapter(
    model: ASRModel,
    adapter_path: Union[str, Path],
    peft_method: Union[PEFT, str] = "lora",
    **peft_kwargs
) -> ASRModel:
    """
    Load adapter weights and apply them to a model.
    
    Args:
        model: Base model (without adapters).
        adapter_path: Path to saved adapter weights (.pt file).
        peft_method: PEFT method to use (must match adapter).
        **peft_kwargs: Additional arguments for PEFT method.
    
    Returns:
        Model with adapter loaded.
    
    Example:
        >>> from nemo.collections.asr.models import ASRModel
        >>> from nemo_asr_peft import load_adapter
        >>> 
        >>> model = ASRModel.restore_from('base_model.nemo')
        >>> model = load_adapter(
        ...     model,
        ...     adapter_path='./adapters/lora_layers_6_7.pt',
        ...     peft_method='lora',
        ...     dim=8,
        ...     alpha=16
        ... )
    """
    adapter_path = Path(adapter_path)
    
    if not adapter_path.exists():
        raise FileNotFoundError(f"Adapter file not found: {adapter_path}")
    
    # Load adapter data
    logging.info(f"Loading adapter from: {adapter_path}")
    adapter_data = torch.load(adapter_path, map_location='cpu')
    
    adapter_weights = adapter_data['adapter_weights']
    metadata = adapter_data.get('metadata', {})
    
    # Infer configuration from adapter if not provided
    adapter_modules = metadata.get('adapter_modules', [])
    if adapter_modules:
        # Extract target_modules from adapter
        if 'target_modules' not in peft_kwargs:
            # Infer from adapter modules
            module_names = sorted(set([m['module'] for m in adapter_modules]))
            layer_indices = sorted(set([m['layer'] for m in adapter_modules]))
            
            # Create target_modules pattern
            if len(layer_indices) == 1:
                pattern = f"*.layers.{layer_indices[0]}.*.{{module_name}}"
            else:
                pattern = f"*.layers.[{'-'.join(map(str, layer_indices))}].*.{{module_name}}"
            
            target_modules = [pattern.format(module_name=m) for m in module_names]
            peft_kwargs['target_modules'] = target_modules
            logging.info(f"Inferred target_modules: {target_modules}")
    
    # Apply PEFT structure
    model = apply_peft_to_model(model, peft_method=peft_method, **peft_kwargs)
    
    # Load adapter weights
    logging.info("Loading adapter weights into model...")
    model_state_dict = model.state_dict()
    
    loaded_count = 0
    for param_name, param_value in adapter_weights.items():
        if param_name in model_state_dict:
            model_state_dict[param_name].copy_(param_value)
            loaded_count += 1
        else:
            logging.warning(f"Parameter {param_name} not found in model state dict")
    
    model.load_state_dict(model_state_dict, strict=False)
    
    logging.info(f"Loaded {loaded_count} adapter parameter tensors")
    
    return model

