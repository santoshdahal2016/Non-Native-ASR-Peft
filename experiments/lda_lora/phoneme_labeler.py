"""
Phoneme Labeling using Phoneme CTC Model.

This module provides functions to generate frame-level phoneme labels
for audio using a frozen phoneme CTC model.
"""

import torch
from typing import Dict, List, Optional
import numpy as np

from nemo.collections.asr.models import EncDecCTCModel
from nemo.utils import logging

from utils import load_audio, get_encoder_frame_duration


def get_frame_level_phonemes(
    model: EncDecCTCModel,
    audio_signal: torch.Tensor,
    audio_length: Optional[torch.Tensor] = None,
    device: str = "cuda"
) -> Dict:
    """
    Get frame-level phoneme predictions from phoneme CTC model.
    
    Args:
        model: Phoneme CTC model (frozen)
        audio_signal: Audio tensor [T] or [B, T]
        audio_length: Optional audio length tensor [B] or scalar
        device: Device to use
    
    Returns:
        Dictionary with:
            - frame_phonemes: List of phoneme names per frame [B, T] (at encoder output rate)
            - frame_duration: Frame duration in seconds at encoder output
    """
    model.eval()
    
    # Ensure batch dimension
    if audio_signal.dim() == 1:
        audio_signal = audio_signal.unsqueeze(0)  # [1, T]
    
    batch_size = audio_signal.shape[0]
    
    # Set audio_length if not provided
    if audio_length is None:
        audio_length = torch.tensor([audio_signal.shape[1]] * batch_size, dtype=torch.long)
    elif isinstance(audio_length, (int, float)):
        audio_length = torch.tensor([int(audio_length)] * batch_size, dtype=torch.long)
    elif audio_length.dim() == 0:
        audio_length = audio_length.unsqueeze(0)
    
    # Move to device
    audio_signal = audio_signal.to(device)
    audio_length = audio_length.to(device)
    
    with torch.no_grad():
        # Preprocess audio
        processed_signal, processed_length = model.preprocessor(
            input_signal=audio_signal,
            length=audio_length
        )
        
        # Forward pass through encoder
        encoded, encoded_len = model.encoder(
            audio_signal=processed_signal,
            length=processed_length
        )
        
        # Get log probabilities from decoder
        log_probs = model.decoder(encoder_output=encoded)  # [B, T, V]
        
        # Get frame-level predictions (argmax per frame) - NO CTC MERGING
        frame_predictions = log_probs.argmax(dim=-1)  # [B, T] - token IDs per frame
        
        # Get vocabulary size (decoder includes blank token)
        decoder_vocab_size = log_probs.shape[-1]
        
        # Convert token IDs to phoneme names
        frame_phonemes = []
        if hasattr(model, 'tokenizer') and model.tokenizer is not None:
            tokenizer = model.tokenizer
            tokenizer_vocab_size = tokenizer.vocab_size
            blank_id = decoder_vocab_size - 1  # Blank is last token in decoder
            
            for b in range(batch_size):
                frame_phonemes_batch = []
                for t in range(frame_predictions.shape[1]):
                    token_id = frame_predictions[b, t].item()
                    
                    # Handle blank token
                    if token_id == blank_id:
                        phoneme = '<blank>'
                    # Handle token IDs within tokenizer vocabulary
                    elif token_id < tokenizer_vocab_size:
                        phoneme = tokenizer.inv_vocab.get(token_id, '<unk>')
                    else:
                        phoneme = '<unk>'
                    
                    frame_phonemes_batch.append(phoneme)
                frame_phonemes.append(frame_phonemes_batch)
        elif hasattr(model.decoder, 'vocabulary'):
            vocab = model.decoder.vocabulary
            vocab_size = len(vocab)
            blank_id = decoder_vocab_size - 1
            
            for b in range(batch_size):
                frame_phonemes_batch = []
                for t in range(frame_predictions.shape[1]):
                    token_id = frame_predictions[b, t].item()
                    
                    if token_id == blank_id:
                        phoneme = '<blank>'
                    elif token_id < vocab_size:
                        phoneme = vocab[token_id]
                    else:
                        phoneme = '<unk>'
                    
                    frame_phonemes_batch.append(phoneme)
                frame_phonemes.append(frame_phonemes_batch)
        else:
            # Fallback
            blank_id = decoder_vocab_size - 1
            for b in range(batch_size):
                frame_phonemes_batch = []
                for t in range(frame_predictions.shape[1]):
                    token_id = frame_predictions[b, t].item()
                    if token_id == blank_id:
                        phoneme = '<blank>'
                    else:
                        phoneme = f"ID_{token_id}"
                    frame_phonemes_batch.append(phoneme)
                frame_phonemes.append(frame_phonemes_batch)
    
    # Get frame duration
    frame_duration = get_encoder_frame_duration(model)
    
    return {
        'frame_phonemes': frame_phonemes,  # [B, T] - list of lists
        'frame_duration': frame_duration
    }


def convert_frame_phonemes_to_timestamps(
    frame_phonemes: List[str],
    frame_duration: float,
    start_time: float = 0.0
) -> List[Dict]:
    """
    Convert frame-level phonemes to timestamped labels.
    
    Args:
        frame_phonemes: List of phoneme names per frame
        frame_duration: Duration of each frame in seconds
        start_time: Start time offset
    
    Returns:
        List of dictionaries with 'start', 'end', 'phoneme' keys
    """
    if not frame_phonemes:
        return []
    
    timestamps = []
    current_phoneme = None
    current_start = start_time
    
    for frame_idx, phoneme in enumerate(frame_phonemes):
        # Skip blank tokens
        if phoneme in ['<blank>', '<pad>', '<unk>', '<bos>', '<eos>']:
            if current_phoneme is not None:
                end_time = start_time + frame_idx * frame_duration
                timestamps.append({
                    'start': current_start,
                    'end': end_time,
                    'phoneme': current_phoneme
                })
                current_phoneme = None
            continue
        
        # If phoneme changed, save previous phoneme and start new one
        if phoneme != current_phoneme:
            # End previous phoneme if exists
            if current_phoneme is not None:
                end_time = start_time + frame_idx * frame_duration
                timestamps.append({
                    'start': current_start,
                    'end': end_time,
                    'phoneme': current_phoneme
                })
            
            # Start new phoneme
            current_phoneme = phoneme
            current_start = start_time + frame_idx * frame_duration
    
    # Don't forget the last phoneme
    if current_phoneme is not None:
        end_time = start_time + len(frame_phonemes) * frame_duration
        timestamps.append({
            'start': current_start,
            'end': end_time,
            'phoneme': current_phoneme
        })
    
    return timestamps


def generate_phoneme_labels_for_audio(
    phoneme_ctc_model: EncDecCTCModel,
    audio_signal: torch.Tensor,
    audio_length: torch.Tensor,
    device: str = "cuda"
) -> List[Dict]:
    """
    Generate timestamped phoneme labels for audio using phoneme CTC model.
    
    Args:
        phoneme_ctc_model: Frozen phoneme CTC model
        audio_signal: Audio tensor [T] or [B, T]
        audio_length: Audio length tensor [B] or scalar
        device: Device to use
    
    Returns:
        List of timestamped phoneme labels (for first sample in batch)
    """
    # Get frame-level phonemes
    outputs = get_frame_level_phonemes(
        phoneme_ctc_model,
        audio_signal,
        audio_length,
        device=device
    )
    
    # Extract frame phonemes for first sample
    frame_phonemes = outputs['frame_phonemes'][0]  # List of phoneme names
    frame_duration = outputs['frame_duration']
    
    # Convert to timestamps
    timestamps = convert_frame_phonemes_to_timestamps(
        frame_phonemes,
        frame_duration,
        start_time=0.0
    )
    
    return timestamps

