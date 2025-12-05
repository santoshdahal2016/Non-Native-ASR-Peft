# Experiment 3: Layer-wise LoRA Adaptation

This experiment implements and evaluates Parameter-Efficient Fine-Tuning (PEFT) using LoRA (Low-Rank Adaptation) for NeMo Conformer CTC models, with focus on selective layer adaptation.

## Overview

The goal of this experiment is to:
- Implement LoRA adapters for NeMo ASR models
- Evaluate different layer selection strategies for LoRA adaptation
- Compare full fine-tuning vs. LoRA fine-tuning
- Optimize LoRA hyperparameters (rank, alpha, dropout)
- Understand which layers benefit most from adaptation

## Model Architecture

- **Base Model**: NeMo Conformer CTC Small/Large
- **PEFT Method**: LoRA (Low-Rank Adaptation)
- **Target Modules**: Linear layers (linear_k, linear_q, linear_v) in attention mechanisms
- **Layer Selection**: Selective layers (e.g., layers 6-8, layers 1-7, etc.)

## PEFT Implementation

This experiment includes a custom PEFT implementation (`nemo_asr_peft/`) for NeMo ASR models, similar to NeMo's LLM PEFT implementation.

### Features

- **LoRA (Low-Rank Adaptation)**: Apply LoRA to selective modules
- **Wildcard Module Matching**: Flexible module selection using patterns
- **Adapter Save/Load**: Save and load adapter weights separately
- **Base Model Freezing**: Automatically freezes base model parameters
- **PyTorch Lightning Integration**: Full callback system support

