# Experiment 2: Phoneme Layer Experiment using TIMIT Dataset

This experiment analyzes how different layers of the Conformer CTC Small model learn phonetic representations using the TIMIT dataset.

## Overview

The goal of this experiment is to:
- Understand which layers of the Conformer model learn phonetic information
- Visualize phoneme embeddings across different layers
- Analyze phonetic clustering quality at each layer
- Determine optimal layers for phonetic representation

## Dataset

- **TIMIT Dataset**: Phonetically transcribed speech dataset
- Requires phoneme alignment files (.PHN) for frame-level analysis
- Standard TIMIT structure with train/test splits

## Files in this Experiment

### Interpretation Scripts
- `interpret/` - Model interpretation tools
  - `cluster_phonetic_embeddings.py` - Cluster embeddings to evaluate phonetic learning
  - `visualize_phoneme_embeddings.py` - Visualize phoneme embeddings using dimensionality reduction

