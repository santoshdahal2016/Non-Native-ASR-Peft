# Accented ASR Research Project

This repository contains research experiments on Automatic Speech Recognition (ASR) for accented speech.
## 📋 Table of Contents

- [Overview](#overview)
- [Experiments](#experiments)
- [Datasets](#datasets)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Contributing](#contributing)

## 🎯 Overview

This project explores three main research directions:

1. **Accent Analysis**: Analyzing how ASR systems perform on accented speech (Nepali-accented English)
2. **Phoneme Layer Analysis**: Understanding which model layers learn phonetic representations
3. **Parameter-Efficient Fine-Tuning**: Implementing LoRA adapters for efficient model adaptation

## 🔬 Experiments

### Experiment 1: Nepali Accent Analysis

**Location**: `experiments/nepali_accent_analysis/`

**Description**: 
Analyzes ASR model performance on Nepali-accented English speech using the Svarah dataset. Performs phoneme-level error analysis to identify accent-specific challenges and compares different ASR models (Conformer, Whisper).

**Key Features**:
- Phoneme-level error analysis (substitutions, deletions, insertions)
- Model comparison (Whisper vs NeMo Conformer)
- Accent-specific pattern detection
- Visualization of error patterns

**See**: [Nepali Accent Analysis README](experiments/nepali_accent_analysis/README.md)

### Experiment 2: Phoneme Layer Experiment

**Location**: `experiments/phoneme_layer_experiment/`

**Description**:
Analyzes how different layers of the Conformer CTC Small model learn phonetic representations using the TIMIT dataset. Uses clustering and visualization techniques to determine optimal layers for phonetic information.

**Key Features**:
- Layer-wise embedding extraction
- Phonetic clustering analysis (ARI, NMI, Homogeneity, Completeness)
- Dimensionality reduction visualizations (PCA, t-SNE, UMAP)
- Frame-level phoneme alignment

**See**: [Phoneme Layer Experiment README](experiments/phoneme_layer_experiment/README.md)

### Experiment 3: Layer-wise LoRA Adaptation

**Location**: `experiments/layerwise_lora_adaptation/`

**Description**:
Implements and evaluates Parameter-Efficient Fine-Tuning (PEFT) using LoRA (Low-Rank Adaptation) for NeMo Conformer CTC models. Focuses on selective layer adaptation strategies to achieve efficient fine-tuning with minimal parameters.

**Key Features**:
- Custom PEFT implementation for NeMo ASR models
- Selective layer LoRA adaptation
- Adapter save/load functionality
- PyTorch Lightning integration

**See**: [Layer-wise LoRA Adaptation README](experiments/layerwise_lora_adaptation/README.md)

## 📊 Datasets

### 1. Svarah Dataset

**Used in**: Experiment 1 (Nepali Accent Analysis)

**Description**: 
Nepali-accented English speech dataset for evaluating ASR performance on accented speech.

**Download**:
- Contact the dataset creators or check the official Svarah dataset repository
- Dataset should be in NeMo-compatible format with JSONL manifest files
- Manifest format: `{"audio_filepath": "path/to/audio.wav", "text": "transcription"}`

**Preprocessing**:
- Use `experiments/nepali_accent_analysis/normalize_manifest.py` to normalize manifest files
- Ensure audio files are in WAV format (16kHz recommended)

**Example manifest entry**:
```json
{"audio_filepath": "/path/to/audio.wav", "text": "Hello world"}
```

### 2. TIMIT Dataset

**Used in**: Experiment 2 (Phoneme Layer Experiment)

**Description**:
Phonetically transcribed speech dataset with frame-level phoneme alignments. Standard benchmark for speech recognition research.

**Download**:
- **Official Source**: Linguistic Data Consortium (LDC)
- **LDC Catalog Number**: LDC93S1
- **Website**: https://catalog.ldc.upenn.edu/LDC93S1
- **Note**: Requires LDC membership/license to download

**Alternative Sources**:
- Some research institutions provide access to TIMIT
- Check with your institution's library or research computing services

**Dataset Structure**:
```
TIMIT/
├── TRAIN/
│   ├── DR1/
│   │   ├── FCJF0/
│   │   │   ├── SA1.WAV
│   │   │   ├── SA1.PHN
│   │   │   └── ...
│   └── ...
└── TEST/
    └── ...
```

**Required Files**:
- `.WAV` - Audio files (16kHz)
- `.PHN` - Phoneme alignment files (format: `start_sample end_sample phoneme`)

**Preprocessing**:
- TIMIT comes pre-processed, but ensure audio files are accessible
- Phoneme alignment files (.PHN) are required for frame-level analysis

## 🚀 Installation

### Prerequisites

- Python 3.10 or higher
- CUDA-capable GPU (recommended for training)
- At least 16GB RAM
- 50GB+ free disk space (for datasets and models)

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd accentedasr
```

### Step 2: Create Virtual Environment

```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate  # On Linux/Mac
# or
venv\Scripts\activate  # On Windows
```

### Step 3: Install Dependencies

```bash
# Install requirements
pip install --upgrade pip
pip install -r requirements.txt
```

**Note**: The `nemo_toolkit[all]` package may take some time to install as it includes many dependencies.

### Step 4: Install NeMo Toolkit (if needed)

If you encounter issues with NeMo installation, you may need to install it separately:

```bash
# Option 1: Install from PyPI (recommended)
pip install nemo_toolkit[all]

# Option 2: Install from source (if needed)
cd NeMo
pip install -e ".[all]"
cd ..
```

### Step 5: Download Pre-trained Models

**Conformer CTC Small Model**:
```bash
# The model should be placed in the models/ folder
# Download from NeMo Model Zoo or HuggingFace
# Example: stt_en_conformer_ctc_small.nemo
```

**Model Download Options**:
1. **NeMo Model Zoo**: https://catalog.ngc.nvidia.com/orgs/nvidia/models/stt_en_conformer_ctc_small
2. **HuggingFace**: Search for "stt_en_conformer_ctc_small"
3. **Direct Download**: Use NeMo's model download utilities

**Place the model in**:
```
models/
└── stt_en_conformer_ctc_small.nemo
```

### Step 6: Verify Installation

```bash
# Test NeMo installation
python -c "from nemo.collections.asr.models import ASRModel; print('NeMo installed successfully')"

# Test other dependencies
python -c "import torch; import transformers; import whisper; print('Dependencies OK')"
```

## 🏃 Quick Start

### Running Experiment 1: Nepali Accent Analysis

```bash
# 1. Prepare your Svarah dataset manifest
# 2. Evaluate a model
python experiments/nepali_accent_analysis/evaluatesvarah/conformer.py \
    --model_path models/stt_en_conformer_ctc_small.nemo \
    --test_manifest /path/to/svarah_manifest.json \
    --output_csv results.csv

# 3. Run phoneme analysis
python experiments/nepali_accent_analysis/run_phoneme_analysis.py
```

**See**: [Nepali Accent Analysis README](experiments/nepali_accent_analysis/README.md) for detailed instructions.

### Running Experiment 2: Phoneme Layer Experiment

```bash
# 1. Download and prepare TIMIT dataset
# 2. Run clustering analysis
python experiments/phoneme_layer_experiment/interpret/cluster_phonetic_embeddings.py \
    --timit_root /path/to/TIMIT \
    --model_path models/stt_en_conformer_ctc_small.nemo \
    --output_dir ./interpret_results \
    --n_clusters 61 \
    --max_samples 1000

# 3. Visualize phoneme embeddings
python experiments/phoneme_layer_experiment/interpret/visualize_phoneme_embeddings.py \
    --timit_root /path/to/TIMIT \
    --model_path models/stt_en_conformer_ctc_small.nemo \
    --output_dir ./interpret_results \
    --method tsne \
    --n_components 2
```

**See**: [Phoneme Layer Experiment README](experiments/phoneme_layer_experiment/README.md) for detailed instructions.

### Running Experiment 3: Layer-wise LoRA Adaptation

```bash
# 1. Prepare your training dataset manifest
# 2. Train with LoRA
python experiments/layerwise_lora_adaptation/finetune_conformer_peft_lightning.py \
    --model_path models/stt_en_conformer_ctc_small.nemo \
    --train_manifest /path/to/train_manifest.json \
    --val_manifest /path/to/val_manifest.json \
    --target_modules "*.layers.[6-8].*.linear_k" "*.layers.[6-8].*.linear_q" "*.layers.[6-8].*.linear_v" \
    --lora_rank 16 \
    --lora_alpha 32 \
    --max_epochs 50 \
    --batch_size 16 \
    --learning_rate 1e-3
```

**See**: [Layer-wise LoRA Adaptation README](experiments/layerwise_lora_adaptation/README.md) for detailed instructions.

## 📁 Project Structure

```
accentedasr/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── .gitignore                  # Git ignore rules
│
├── models/                      # Pre-trained models
│   └── stt_en_conformer_ctc_small.nemo
│
├── experiments/                 # All research experiments
│   ├── README.md              # Experiments overview
│   ├── nepali_accent_analysis/      # Experiment 1
│   │   ├── README.md
│   │   ├── evaluatesvarah/         # Evaluation scripts
│   │   ├── analysis/               # Phoneme analysis tools
│   │   └── ...
│   ├── phoneme_layer_experiment/   # Experiment 2
│   │   ├── README.md
│   │   ├── interpret/              # Interpretation tools
│   │   └── ...
│   └── layerwise_lora_adaptation/  # Experiment 3
│       ├── README.md
│       ├── finetune_conformer_peft_lightning.py
│       ├── nemo_asr_peft/          # PEFT implementation
│       └── ...
│
├── datasets/                    # Dataset processing utilities
│   ├── README.md
│   └── normalize_manifest.py
│
├── scripts/                     # Utility scripts
│   ├── README.md
│   └── extract_tokenizer.py
│
└── [output directories]        # Generated during experiments
    ├── nemo_experiments_peft_lightning/
    ├── interpret_results/
    └── phoneme_analysis/
```

