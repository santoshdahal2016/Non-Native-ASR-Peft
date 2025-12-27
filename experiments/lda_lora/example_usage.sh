#!/bin/bash
# Example usage script for LDA-Guided LoRA Adaptation

# Step 1: Calculate native phoneme centroids
echo "Step 1: Calculating native phoneme centroids..."
python calculate_phoneme_cluster_offline.py \
    --config config.yaml

# Step 2: Train LoRA adapters with residual supervision
echo "Step 2: Training LoRA adapters..."
python train.py --config config.yaml

