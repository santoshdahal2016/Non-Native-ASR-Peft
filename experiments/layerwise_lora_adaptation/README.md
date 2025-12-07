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



## Results 

###  The "Broken Chain" Effect (Covariate Shift)
This phenomenon is a classic example of Internal Covariate Shift and the hierarchical nature of ASR models. Even if the middle layers are where the "phonetic heavy lifting" happens, adapting them in isolation often fails for the following reasons:

1. The "Broken Chain" Effect (Covariate Shift)
The layers in a deep neural network are like a bucket brigade.

Middle Layers (6-8): Produce "Phonetic Features" (X).
Last Layers (9-16): Are trained to expect exactly X to produce text.
When you apply LoRA to the Middle Layers, you change their output to X′
(accent-adapted features). Even if X′ is "better" for the accent, it is different from what the frozen Last Layers were trained to expect. The frozen last layers are now receiving "out-of-distribution" inputs and fail to process them correctly.

Solution: You must adapt the Last Layers so they can "re-align" themselves to understand the new output from the Middle Layers.

2. Acoustic vs. Lexical Adaptation
Accents affect speech at two levels:

Acoustic (Sound): "The frequency of this vowel is slightly different." (Handled by Middle Layers).
Lexical (Pronunciation): "This speaker swaps 'v' for 'b' or drops the 'h'." (Handled by Last Layers).
If you only adapt the middle layers, you might fix the sound quality, but the model


Lexical (Pronunciation): "This speaker swaps 'v' for 'b' or drops the 'h'." (Handled by Last Layers).
If you only adapt the middle layers, you might fix the sound quality, but the model still doesn't know that for this speaker, that specific sound pattern should map to a different word or token. The upper layers (closer to the output) are responsible for this "Language Modeling" or "Pronunciation Mapping" task.

3. Gradient Flow Bottleneck
The CTC loss is calculated at the very end of the network.

If the Last Layers are frozen and misaligned with the accent, they act as a "noisy filter."
The gradients that flow back to the Middle Layers become noisy or weak, preventing the Middle Layers from learning effectively.
Unfreezing the Last Layers "opens the gate," allowing clear error signals to flow back to the Middle Layers.