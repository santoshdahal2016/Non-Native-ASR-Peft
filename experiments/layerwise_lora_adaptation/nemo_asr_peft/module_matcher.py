"""
Module matching system for PEFT in ASR models.

This module provides functionality to match and select modules for PEFT application,
similar to NeMo's LLM PEFT ModuleMatcher.
"""

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import torch.nn as nn

from nemo.utils import logging


def wildcard_match(pattern: str, key: str) -> bool:
    """
    Return whether the pattern (target module to add LoRA) matches the key (model weight name).
    
    Supports:
    - Wildcards: * matches any characters
    - Range patterns: [6-7] matches 6 or 7
    - Multiple ranges: [4-9] matches 4, 5, 6, 7, 8, or 9
    
    Args:
        pattern: Pattern with wildcards (e.g., "*.layers.[6-7].*.linear_v")
        key: Full module name (e.g., "encoder.layers.6.self_attn.linear_v")
    
    Returns:
        True if pattern matches key.
    
    Example:
        >>> wildcard_match("*.layers.0.*.linear_v", "encoder.layers.0.self_attn.linear_v")
        True
        >>> wildcard_match("*.layers.[6-7].*.linear_v", "encoder.layers.6.self_attn.linear_v")
        True
        >>> wildcard_match("*.layers.[6-7].*.linear_v", "encoder.layers.8.self_attn.linear_v")
        False
    """
    if key is None:
        return False
    
    # Convert range patterns [X-Y] to regex (X|X+1|...|Y)
    def replace_range(match):
        range_str = match.group(1)
        if '-' in range_str:
            start, end = map(int, range_str.split('-'))
            # Create regex pattern: (6|7) for [6-7]
            # Don't use word boundaries since we're matching with explicit dots
            # The dots in the pattern serve as boundaries
            return f"({'|'.join(map(str, range(start, end + 1)))})"
        else:
            # Single number: [6] -> (6)
            return f"({range_str})"
    
    # Replace [X-Y] patterns with regex FIRST (before replacing *)
    pattern_regex = re.sub(r'\[([0-9-]+)\]', replace_range, pattern)
    
    # Escape literal dots (but not dots that will be part of .* from wildcards)
    # We need to escape dots that are not preceded by a backslash and not part of .*
    # Strategy: escape all dots, then replace * with .* (which adds a dot back)
    pattern_regex = pattern_regex.replace(".", r"\.")
    
    # Replace * with .* for regex (this adds a dot back, which is what we want)
    # Note: .* will match any characters, including dots
    pattern_regex = pattern_regex.replace("*", ".*")
    
    # Compile and match
    regex_pattern = re.compile("^" + pattern_regex + "$")
    return regex_pattern.match(key) is not None


@dataclass
class ModuleMatcher:
    # Note: target_modules and exclude_modules are intentionally NOT defined here as fields
    # to avoid dataclass multiple inheritance conflicts. Subclasses should define them.
    # We'll access them as attributes that subclasses must provide.
    """
    Module matcher for selecting which modules to apply PEFT to.
    
    This class provides flexible module selection using:
    - Target modules: Explicit list of module names/patterns
    - Exclude modules: Modules to exclude from PEFT
    - Wildcard patterns: Pattern matching for flexible selection
    
    Args:
        target_modules: List of module names or patterns to apply PEFT to.
                       Can include wildcards (e.g., "*.layers.0.*.linear_v").
        exclude_modules: List of module names or patterns to exclude from PEFT.
        canonical_mapping: Dictionary mapping canonical names to sets of actual module names.
    
    Example:
        >>> matcher = ModuleMatcher(
        ...     target_modules=['*.layers.[6-7].*.linear_v'],
        ...     exclude_modules=['embedding', 'output']
        ... )
        >>> matcher.match(module, name='linear_v', prefix='encoder.layers.6.self_attn')
        ('*.layers.[6-7].*.linear_v', 'encoder.layers.6.self_attn.linear_v')
    """
    
    # target_modules and exclude_modules should be defined by subclasses
    # We don't define them here to avoid dataclass inheritance conflicts
    exclude_modules: List[str] = field(default_factory=list)
    canonical_mapping: Dict[str, Set] = field(default_factory=lambda: defaultdict(set))
    
    def match(
        self, 
        m: nn.Module, 
        name: Optional[str] = None, 
        prefix: Optional[str] = None
    ) -> Optional[Tuple[str, str]]:
        """
        Determines whether a given module matches specified target patterns.
        
        This function checks if the provided module should be included based on
        predefined mapping rules (canonical_mapping, target_modules, and exclude_modules).
        
        Args:
            m: The module being checked.
            name: The module's name.
            prefix: A prefix to be used in constructing full_name.
        
        Returns:
            Tuple of (matching_pattern, full_name) if a match is found, None otherwise.
        
        Matching Logic:
        1) If canonical_mapping is defined, it checks:
           - Whether name exactly matches a pattern.
           - Whether full_name matches any regex pattern in canonical_mapping.
        2) If target_modules is defined, it follows the same logic.
        3) If neither is defined, it ensures:
           - name is not in exclude_modules.
           - full_name does not match any exclude_modules patterns.
           - m is an instance of nn.Linear.
        """
        full_name = f"{prefix}.{name}" if prefix else name
        
        if full_name is None:
            return None
        
        # 1. Check canonical_mapping
        if len(self.canonical_mapping) > 0:
            assert len(self.exclude_modules) == 0, "Cannot use exclude_modules with canonical_mapping"
            for pattern in self.canonical_mapping:
                if name == pattern or wildcard_match(pattern, full_name):
                    return (pattern, full_name)
        
        # 2. Check target_modules (must be defined by subclass)
        elif hasattr(self, 'target_modules') and self.target_modules is not None and len(self.target_modules) > 0:
            assert len(self.exclude_modules) == 0, "Cannot use exclude_modules with target_modules"
            for pattern in self.target_modules:
                # Check both exact name match and wildcard pattern match
                if name == pattern:
                    logging.debug(f"ModuleMatcher: Exact name match - name='{name}', pattern='{pattern}', full_name='{full_name}'")
                    return (pattern, full_name)
                elif wildcard_match(pattern, full_name):
                    logging.debug(f"ModuleMatcher: Wildcard match - pattern='{pattern}', full_name='{full_name}'")
                    return (pattern, full_name)
                else:
                    logging.debug(f"ModuleMatcher: No match - name='{name}', pattern='{pattern}', full_name='{full_name}'")
        
        # 3. Check exclude_modules (inverse matching)
        else:
            # Check if module should be excluded
            if name in self.exclude_modules:
                return None
            if any(wildcard_match(pattern, full_name) for pattern in self.exclude_modules):
                return None
            
            # If not excluded and is a Linear layer, include it
            return (name, full_name)
        
        return None
    
    def add_target_pattern(self, pattern: str):
        """
        Add a target pattern to the matcher.
        
        Args:
            pattern: Pattern to add (e.g., "*.layers.6.*.linear_v").
        """
        if pattern not in self.target_modules:
            self.target_modules.append(pattern)
    
    def add_exclude_pattern(self, pattern: str):
        """
        Add an exclude pattern to the matcher.
        
        Args:
            pattern: Pattern to exclude (e.g., "embedding").
        """
        if pattern not in self.exclude_modules:
            self.exclude_modules.append(pattern)

