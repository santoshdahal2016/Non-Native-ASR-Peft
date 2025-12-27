"""
Dataset and DataLoader for LDA-Guided LoRA Training.

This module provides:
1. Dataset class that loads audio, text, and phoneme labels
2. DataLoader utilities for training

Note: Phoneme labels are generated on-the-fly using the phoneme CTC model
during training, not loaded from pre-computed files. This allows training
on non-native accented speech while comparing against native phoneme centroids.
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

from utils import load_audio
from nemo.utils import logging


class LDALoRADataset(Dataset):
    """
    Dataset for LDA-Guided LoRA training.
    
    Loads:
    - Audio files from manifest
    - Text transcripts
    
    Note: Phoneme labels are NOT loaded from files. They are generated
    on-the-fly during training using the phoneme CTC model. This allows
    training on non-native accented speech while comparing against native
    phoneme centroids computed from LibriSpeech.
    """
    
    def __init__(
        self,
        manifest_path: str,
        sample_rate: int = 16000,
        max_duration: float = 20.0,
        min_duration: float = 0.1
    ):
        """
        Initialize dataset.
        
        Args:
            manifest_path: Path to manifest file (JSONL format)
            sample_rate: Audio sample rate
            max_duration: Maximum audio duration in seconds
            min_duration: Minimum audio duration in seconds
        """
        self.manifest_path = manifest_path
        self.sample_rate = sample_rate
        self.max_duration = max_duration
        self.min_duration = min_duration
        
        # Load manifest
        self.entries = self._load_manifest()
        
        logging.info(f"Loaded {len(self.entries)} entries from manifest")
        logging.info("Phoneme labels will be generated on-the-fly during training using phoneme CTC model")
    
    def _load_manifest(self) -> List[Dict]:
        """Load manifest file."""
        entries = []
        with open(self.manifest_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    entry = json.loads(line)
                    # Filter by duration
                    duration = entry.get('duration', 0)
                    if self.min_duration <= duration <= self.max_duration:
                        entries.append(entry)
        return entries
    
    
    def __len__(self) -> int:
        return len(self.entries)
    
    def __getitem__(self, idx: int) -> Dict:
        """
        Get a single data sample.
        
        Note: phoneme_labels is set to None here. Labels will be generated
        on-the-fly during training using the phoneme CTC model.
        """
        entry = self.entries[idx]
        
        # Load audio
        audio_path = entry['audio_filepath']
        audio_signal = load_audio(audio_path, sample_rate=self.sample_rate)
        audio_length = len(audio_signal)
        
        # Get text
        text = entry.get('text', '')
        
        # Phoneme labels will be generated during training using phoneme CTC model
        # This allows training on non-native speech while comparing against native centroids
        
        return {
            'audio_signal': audio_signal,
            'audio_length': audio_length,
            'text': text,
            'phoneme_labels': None,  # Generated on-the-fly during training
            'audio_path': audio_path
        }


def collate_fn(batch: List[Dict], pad_token_id: int = 0) -> Dict:
    """
    Collate function for batching.
    
    Args:
        batch: List of samples from dataset
        pad_token_id: Token ID for padding
    
    Returns:
        Batched dictionary
    """
    # Get batch size
    batch_size = len(batch)
    
    # Pad audio signals
    audio_signals = [item['audio_signal'] for item in batch]
    audio_lengths = torch.tensor([item['audio_length'] for item in batch], dtype=torch.long)
    max_audio_len = max(audio_lengths).item()
    
    # Pad audio to same length
    padded_audio = torch.zeros(batch_size, max_audio_len, dtype=torch.float32)
    for i, audio in enumerate(audio_signals):
        padded_audio[i, :len(audio)] = audio
    
    # Get texts and phoneme labels
    texts = [item['text'] for item in batch]
    phoneme_labels_list = [item['phoneme_labels'] for item in batch]
    audio_paths = [item['audio_path'] for item in batch]
    
    return {
        'audio_signal': padded_audio,
        'audio_length': audio_lengths,
        'text': texts,
        'phoneme_labels': phoneme_labels_list,
        'audio_path': audio_paths
    }


def create_dataloader(
    manifest_path: str,
    batch_size: int = 16,
    num_workers: int = 8,
    shuffle: bool = True,
    sample_rate: int = 16000,
    max_duration: float = 20.0,
    min_duration: float = 0.1
) -> DataLoader:
    """
    Create DataLoader for training.
    
    Args:
        manifest_path: Path to manifest file
        batch_size: Batch size
        num_workers: Number of worker processes
        shuffle: Whether to shuffle data
        sample_rate: Audio sample rate
        max_duration: Maximum audio duration
        min_duration: Minimum audio duration
    
    Returns:
        DataLoader instance
    
    Note: Phoneme labels are generated on-the-fly during training using
    the phoneme CTC model, not loaded from files.
    """
    dataset = LDALoRADataset(
        manifest_path=manifest_path,
        sample_rate=sample_rate,
        max_duration=max_duration,
        min_duration=min_duration
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=True  # Drop last incomplete batch
    )
    
    return dataloader

