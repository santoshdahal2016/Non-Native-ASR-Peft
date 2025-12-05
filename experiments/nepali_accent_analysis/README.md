# Experiment 1: Nepali Accent Analysis using Svarah Dataset

This experiment focuses on analyzing Nepali-accented English speech recognition performance using the Svarah dataset.

## Overview

The goal of this experiment is to:
- Evaluate ASR model performance on Nepali-accented English speech
- Perform phoneme-level error analysis to identify accent-specific challenges
- Compare different ASR models (Conformer, Whisper) on the Svarah dataset

## Dataset

- **Svarah Dataset**: Nepali-accented English speech dataset
- Manifest files should be in JSONL format as required by NeMo

## Files in this Experiment

### Evaluation Scripts
- `evaluatesvarah/` - Evaluation scripts for Svarah dataset
  - `conformer.py` - Evaluate Conformer models on Svarah
  - `wispher.py` - Evaluate Whisper models on Svarah

### Analysis Tools
- `analysis/` - Phoneme-level error analysis
  - `phoneme.py` - Main phoneme analyzer
  - `visualize_phoneme_errors.py` - Visualization tools

### Utility Scripts
- `generate_phoneme_alignments.py` - Generate phoneme alignments for audio
- `run_phoneme_analysis.py` - Run phoneme-level analysis on results

### Documentation
- `ACCENT_ANALYSIS_METHODOLOGY.md` - Detailed methodology for accent analysis

## Usage

### Running Evaluation

```bash
# Evaluate Conformer model
python experiments/nepali_accent_analysis/evaluatesvarah/conformer.py \
    --model_path stt_en_conformer_ctc_small.nemo \
    --test_manifest /path/to/svarah_manifest.json \
    --output_csv results.csv

# Evaluate Whisper model
python experiments/nepali_accent_analysis/evaluatesvarah/wispher.py \
    --test_manifest /path/to/svarah_manifest.json \
    --output_csv results.csv
```

### Running Phoneme Analysis

#### Quick Analysis Script

```bash
# Quick analysis using the runner script
python experiments/nepali_accent_analysis/run_phoneme_analysis.py
```

This will automatically analyze all CSV files found in the current directory.

#### Direct Analysis

```bash
# Analyze a single model
python experiments/nepali_accent_analysis/analysis/phoneme.py results.csv

# Compare multiple models
python experiments/nepali_accent_analysis/analysis/phoneme.py \
    model1_results.csv model2_results.csv --compare

# Specify output directory
python experiments/nepali_accent_analysis/analysis/phoneme.py \
    results.csv --output-dir my_analysis
```

