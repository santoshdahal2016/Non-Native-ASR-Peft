#!/usr/bin/env python3
"""
Phoneme Processing Utilities

This module provides functions for:
1. Loading manifest files
2. Converting text to phonemes using G2P
3. Processing manifest files to phoneme format
4. Creating phoneme tokenizers
"""

import json
import os
from typing import List, Dict, Set

from nemo.collections.common.tokenizers.tokenizer_spec import TokenizerSpec
from nemo.utils import logging

try:
    from g2p_en import G2p
    G2P_AVAILABLE = True
except ImportError:
    G2P_AVAILABLE = False
    print("Warning: g2p_en not installed. Install with: pip install g2p-en")
    print("Falling back to character-level tokenization.")


def load_manifest(manifest_path: str) -> List[Dict]:
    """Load manifest file (JSONL format)."""
    entries = []
    with open(manifest_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def text_to_phonemes(text: str, g2p: 'G2p' = None) -> List[str]:
    """
    Convert text to phonemes using G2P.
    
    Args:
        text: Input text string
        g2p: G2P converter instance (optional)
    
    Returns:
        List of phoneme strings
    """
    if g2p is None:
        if not G2P_AVAILABLE:
            # Fallback: use character-level
            return list(text.lower().replace(' ', '|'))
        g2p = G2p()
    
    try:
        # Normalize text to lowercase
        text = text.lower().strip()
        phonemes = g2p(text)
        # Filter out space markers but keep phonemes
        phonemes = [p for p in phonemes if p != ' ']
        if not phonemes:
            # Fallback if G2P returns empty
            return list(text.replace(' ', '|'))
        return phonemes
    except Exception as e:
        logging.warning(f"Error converting '{text}' to phonemes: {e}")
        # Fallback: use character-level
        return list(text.lower().replace(' ', '|'))


def process_manifest_to_phonemes(
    manifest_path: str,
    output_manifest_path: str,
    g2p: 'G2p' = None
) -> Set[str]:
    """
    Process manifest file and convert text to phonemes.
    
    Args:
        manifest_path: Path to input manifest file
        output_manifest_path: Path to save output manifest with phonemes
        g2p: G2P converter instance (optional)
    
    Returns:
        Set of all unique phonemes found in the dataset
    """
    entries = load_manifest(manifest_path)
    
    if g2p is None and G2P_AVAILABLE:
        g2p = G2p()
    
    all_phonemes = set()
    processed_entries = []
    
    logging.info(f"Processing {len(entries)} entries...")
    for entry in entries:
        text = entry.get('text', '')
        if not text:
            continue
        
        # Convert to phonemes
        phonemes = text_to_phonemes(text, g2p)
        phoneme_string = ' '.join(phonemes)
        
        # Collect unique phonemes
        all_phonemes.update(phonemes)
        
        # Create new entry with phoneme text
        new_entry = entry.copy()
        new_entry['text'] = phoneme_string
        processed_entries.append(new_entry)
    
    # Save processed manifest
    with open(output_manifest_path, 'w') as f:
        for entry in processed_entries:
            f.write(json.dumps(entry) + '\n')
    
    logging.info(f"Processed {len(processed_entries)} entries")
    logging.info(f"Found {len(all_phonemes)} unique phonemes: {sorted(all_phonemes)}")
    
    return all_phonemes


class PhonemeTokenizer(TokenizerSpec):
    """
    Custom tokenizer for multi-character phonemes.
    Extends TokenizerSpec to support phoneme-level tokenization.
    """
    
    def __init__(self, vocab: List[str]):
        """
        Initialize phoneme tokenizer.
        
        Args:
            vocab: List of phoneme strings (vocabulary)
        """
        self.vocab = {}
        self.inv_vocab = {}
        
        # Add special tokens first
        special_tokens = ['<pad>', '<unk>', '<bos>', '<eos>']
        for i, token in enumerate(special_tokens):
            self.vocab[token] = i
            self.inv_vocab[i] = token
        
        # Add phonemes
        count = len(special_tokens)
        for phoneme in sorted(vocab):
            if phoneme not in self.vocab:
                self.vocab[phoneme] = count
                self.inv_vocab[count] = phoneme
                count += 1
        
        self.vocab_size = len(self.vocab)
        self.pad_id = self.vocab.get('<pad>', 0)
        self.unk_id = self.vocab.get('<unk>', 1)
        self.bos_id = self.vocab.get('<bos>', 2)
        self.eos_id = self.vocab.get('<eos>', 3)
    
    def text_to_tokens(self, text: str) -> List[str]:
        """Convert text (space-separated phonemes) to list of phoneme tokens."""
        return text.strip().split()
    
    def tokens_to_text(self, tokens: List[str]) -> str:
        """Convert list of phoneme tokens to text (space-separated)."""
        return ' '.join(tokens)
    
    def text_to_ids(self, text: str) -> List[int]:
        """Convert text to token IDs."""
        tokens = self.text_to_tokens(text)
        return [self.vocab.get(token, self.unk_id) for token in tokens]
    
    def ids_to_text(self, ids: List[int]) -> str:
        """Convert token IDs to text."""
        tokens = [self.inv_vocab.get(id, '<unk>') for id in ids]
        # Filter out special tokens
        tokens = [t for t in tokens if t not in ['<pad>', '<bos>', '<eos>', '<unk>']]
        return self.tokens_to_text(tokens)
    
    def tokens_to_ids(self, tokens: List[str]) -> List[int]:
        """Convert tokens to IDs."""
        return [self.vocab.get(token, self.unk_id) for token in tokens]
    
    def ids_to_tokens(self, ids: List[int]) -> List[str]:
        """Convert IDs to tokens."""
        return [self.inv_vocab.get(id, '<unk>') for id in ids]


def create_phoneme_tokenizer(phonemes: Set[str], tokenizer_dir: str = None) -> PhonemeTokenizer:
    """
    Create a phoneme tokenizer from a set of phonemes.
    
    Args:
        phonemes: Set of phoneme strings
        tokenizer_dir: Directory to save tokenizer (optional)
    
    Returns:
        PhonemeTokenizer instance
    """
    # Sort phonemes for consistent ordering
    sorted_phonemes = sorted(phonemes)
    
    # Save vocabulary file for reference
    if tokenizer_dir:
        os.makedirs(tokenizer_dir, exist_ok=True)
        vocab_path = os.path.join(tokenizer_dir, 'vocab.txt')
        
        with open(vocab_path, 'w', encoding='utf-8') as f:
            for phoneme in sorted_phonemes:
                f.write(phoneme + '\n')
        
        logging.info(f"Saved vocabulary to {vocab_path} with {len(sorted_phonemes)} phonemes")
    
    # Create custom phoneme tokenizer
    tokenizer = PhonemeTokenizer(vocab=sorted_phonemes)
    
    logging.info(f"Created phoneme tokenizer with {tokenizer.vocab_size} tokens ({len(sorted_phonemes)} phonemes + special tokens)")
    
    return tokenizer

