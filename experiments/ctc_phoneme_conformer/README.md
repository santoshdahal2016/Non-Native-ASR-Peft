# Phoneme CTC Conformer Training

This directory contains code to train a Phoneme CTC model based on Conformer CTC architecture.

## Overview

The training script:
1. Loads separate manifest files for training, validation, and optionally testing
2. Converts text to phonemes using grapheme-to-phoneme (G2P) conversion for each manifest
3. Creates a phoneme tokenizer from all unique phonemes across all datasets
4. Creates a fresh Conformer CTC model from scratch
5. Trains the model on phoneme sequences

## Requirements

- Python 3.8+
- NeMo Toolkit
- g2p-en: `pip install g2p-en`
- PyTorch Lightning
- CUDA-capable GPU (recommended)

## Usage

### Basic Usage (Recommended)

```bash
python train.py \
    --train_manifest /mnt/diyo_data/datasets/librispeechData/manifest/train_manifest.json \
    --val_manifest /mnt/diyo_data/datasets/librispeechData/manifest/val_manifest.json \
    --test_manifest /mnt/diyo_data/datasets/librispeechData/manifest/test_clean_manifest.json
```

### With Configuration File

```bash
python train.py --config config.yaml
```

### With Custom Parameters

```bash
python train.py \
    --train_manifest /path/to/train_manifest.json \
    --val_manifest /path/to/val_manifest.json \
    --test_manifest /path/to/test_manifest.json \
    --output_dir ./output \
    --batch_size 16 \
    --learning_rate 1e-3 \
    --max_epochs 50
```

### Legacy Mode (Single Manifest)

For backward compatibility, you can still use a single manifest file (it will be used for both training and validation):

```bash
python train.py --manifest /path/to/manifest.json
```

## Configuration

Edit `config.yaml` to customize training parameters:

- `train_manifest`: Path to training manifest file (JSONL format)
- `val_manifest`: Path to validation manifest file (JSONL format)
- `test_manifest`: Path to test manifest file (JSONL format, optional)
- `training`: Training hyperparameters (batch_size, learning_rate, max_epochs, etc.)
- `hardware`: Hardware settings (devices, precision)

## Manifest Format

The input manifest should be in JSONL format, with each line containing:

```json
{"audio_filepath": "/path/to/audio.wav", "duration": 10.5, "text": "HELLO WORLD"}
```

The script will automatically convert the text to phonemes using G2P.

## Output

The training script produces:
- `train_phoneme_manifest.json`: Training manifest with phoneme transcriptions
- `val_phoneme_manifest.json`: Validation manifest with phoneme transcriptions
- `test_phoneme_manifest.json`: Test manifest with phoneme transcriptions (if test_manifest provided)
- `tokenizer/vocab.txt`: Phoneme vocabulary (built from all datasets)
- `phoneme_ctc_model.nemo`: Trained model
- Training logs and checkpoints in the output directory

## Notes

- The script uses `g2p-en` for grapheme-to-phoneme conversion
- If G2P is not available, it falls back to character-level tokenization
- The model is trained from scratch with a fresh Conformer CTC architecture
- The model is built specifically for the phoneme vocabulary size



python ckpt_to_nemo.py --ckpt_path /home/diyogpu1/experiments/accentedasr/experiments/ctc_phoneme_conformer/phoneme_ctc_output/phoneme_ctc_conformer/2025-12-25_17-55-29/checkpoints/phoneme_ctc_conformer--val_loss=13.1855-epoch=24.ckpt --tokenizer_dir /home/diyogpu1/experiments/accentedasr/experiments/ctc_phoneme_conformer/phoneme_ctc_output/tokenizer --output_dir /home/diyogpu1/experiments/accentedasr/experiments/ctc_phoneme_conformer/phoneme_ctc_output --output_name phoneme_ctc_model_epoch24.nemo



python inference.py \
    --model_path /home/diyogpu1/experiments/accentedasr/experiments/ctc_phoneme_conformer/phoneme_ctc_output/phoneme_ctc_model_epoch24.nemo \
    --manifest /home/diyogpu1/experiments/accentedasr/experiments/ctc_phoneme_conformer/phoneme_ctc_output/test_phoneme_manifest.json \
    --output_dir ./inference_output \
    --max_samples 10

python labeling_phone.py \
    --model_path /home/diyogpu1/experiments/accentedasr/experiments/ctc_phoneme_conformer/phoneme_ctc_output/phoneme_ctc_model_epoch24.nemo \
    --manifest /home/diyogpu1/experiments/accentedasr/experiments/ctc_phoneme_conformer/phoneme_ctc_output/train_phoneme_manifest.json \
    --output_dir ./phoneme_labels