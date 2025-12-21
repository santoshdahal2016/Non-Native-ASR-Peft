#!/usr/bin/env python3
"""
Linguistic phoneme clustering visualization on TIMIT.

This script is adapted from:
`experiments/phoneme_layer_experiment/interpret/visualize_phoneme_embeddings.py`

It:
1. Loads TIMIT with phoneme alignments
2. Extracts layer-wise embeddings from a Conformer CTC model
3. Maps each phoneme to a *linguistic* class (Vowels, Fricatives, Stops, etc.)
4. Visualizes, per layer, how well those high-level classes cluster in embedding space

Two main visualization modes:
- "strong": all frame embeddings, colored by linguistic class
- "simple": class centroids only (one point per class per layer), for a cleaner view
"""

import argparse
import os
import json
from pathlib import Path
from collections import defaultdict

import torch
import numpy as np
from tqdm import tqdm
import soundfile as sf
import matplotlib

matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

try:
    from umap import UMAP

    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False
    print("Warning: UMAP not available. Install with: pip install umap-learn")

import nemo.collections.asr as nemo_asr
from nemo.collections.asr.modules.conformer_encoder import (
    ConformerMultiLayerFeatureExtractor,
)


# -----------------------------
# Linguistic classes / mapping
# -----------------------------

LINGUISTIC_CLASSES = {
    "Vowels": [
        "aa",
        "ae",
        "ah",
        "ao",
        "aw",
        "ax",
        "ax-h",
        "axr",
        "ay",
        "eh",
        "er",
        "ey",
        "ih",
        "ix",
        "iy",
        "ow",
        "oy",
        "uh",
        "uw",
        "ux",
    ],
    "Fricatives": [
        "f",
        "v",
        "th",
        "dh",
        "s",
        "z",
        "sh",
        "zh",
        "hh",
    ],
    "Stops": [
        "p",
        "b",
        "t",
        "d",
        "k",
        "g",
    ],
    "Nasals": [
        "m",
        "n",
        "ng",
    ],
    "Affricates": [
        "ch",
        "jh",
    ],
    "Liquids/Glides": [
        "l",
        "r",
        "w",
        "y",
    ],
    "Silence/Closure": [
        "sil",
        "pau",
        "cl",
    ],
}

PHONEME_TO_CLASS = {}
for cls, phns in LINGUISTIC_CLASSES.items():
    for p in phns:
        PHONEME_TO_CLASS[p] = cls


class PhonemeEmbeddingExtractor:
    """Extract embeddings for specific phoneme frames from different layers."""

    def __init__(self, model, device: str = "cuda"):
        self.model = model
        self.device = device
        self.model.eval()
        self.model.to(device)

        # Get number of encoder layers
        if hasattr(model, "encoder") and hasattr(model.encoder, "layers"):
            self.num_layers = len(model.encoder.layers)
        else:
            raise ValueError("Model does not have encoder.layers attribute")

        print(f"Model has {self.num_layers} encoder layers")

        # Extract all layers at once
        all_layer_indices = list(range(self.num_layers))
        self.feature_extractor = ConformerMultiLayerFeatureExtractor(
            encoder=model.encoder,
            layer_idx_list=all_layer_indices,
            detach=True,
            convert_to_cpu=False,
        )
        self.feature_extractor.to(device)
        self.feature_extractor.eval()

    def extract_phoneme_embeddings(
        self, audio_signal: torch.Tensor, audio_length: torch.Tensor, phoneme_frames
    ):
        """
        Extract embeddings for specific phoneme frames.

        Args:
            audio_signal: [T] or [1, T] tensor
            audio_length: scalar or [1] tensor
            phoneme_frames: list[(frame_idx, phoneme)]

        Returns:
            dict[layer_idx][phoneme] -> list[np.ndarray[D]]
        """
        # Ensure batch dimension
        if audio_signal.dim() == 1:
            audio_signal = audio_signal.unsqueeze(0)

        if isinstance(audio_length, (int, float)):
            audio_length = torch.tensor([audio_length], dtype=torch.long)
        elif isinstance(audio_length, torch.Tensor) and audio_length.dim() == 0:
            audio_length = audio_length.unsqueeze(0)

        audio_signal = audio_signal.to(self.device)
        audio_length = audio_length.to(self.device)

        # Preprocess
        with torch.no_grad():
            processed_signal, processed_length = self.model.preprocessor(
                input_signal=audio_signal, length=audio_length
            )

        # Extract all layer features
        with torch.no_grad():
            encoded_list, encoded_len_list = self.feature_extractor(
                audio_signal=processed_signal, length=processed_length
            )

        phoneme_embeddings = {
            layer_idx: defaultdict(list) for layer_idx in range(self.num_layers)
        }

        for frame_idx, phoneme in phoneme_frames:
            for layer_idx in range(self.num_layers):
                # encoded_list[layer_idx] shape: [B, D, T]
                layer_emb = encoded_list[layer_idx][0]  # [D, T]
                max_frames = layer_emb.shape[1]
                if frame_idx < max_frames:
                    vec = layer_emb[:, frame_idx].cpu().numpy()
                    phoneme_embeddings[layer_idx][phoneme].append(vec)

        return phoneme_embeddings


def load_timit_phonemes(timit_root, target_phonemes=None, max_samples=None):
    """Load TIMIT dataset with phoneme alignments, filtering optionally."""
    timit_path = Path(timit_root)
    if not timit_path.exists():
        raise FileNotFoundError(f"TIMIT root directory not found: {timit_root}")

    print(f"Searching for TIMIT files in: {timit_path.absolute()}")
    data = []

    for split in ["TRAIN", "TEST"]:
        split_path = timit_path / split
        if not split_path.exists():
            print(f"Warning: {split} directory not found, skipping...")
            continue

        print(f"Searching in {split_path.absolute()}...")

        wav_files_lower = set(split_path.rglob("*.wav"))
        wav_files_upper = set(split_path.rglob("*.WAV"))
        wav_files = list(wav_files_lower | wav_files_upper)

        print(f"Found {len(wav_files)} .wav/.WAV files in {split}")

        for wav_file in tqdm(wav_files, desc=f"Loading {split}"):
            phn_file = wav_file.with_suffix(".PHN")
            if not phn_file.exists():
                phn_file = wav_file.with_suffix(".phn")
            if not phn_file.exists():
                continue

            phonemes = []
            with open(phn_file, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) < 3:
                        continue
                    start = int(parts[0])
                    end = int(parts[1])
                    phn = parts[2]

                    if target_phonemes is None or phn in target_phonemes:
                        phonemes.append(
                            {
                                "start": start,
                                "end": end,
                                "phoneme": phn,
                            }
                        )

            if phonemes:
                data.append(
                    {
                        "audio_path": str(wav_file),
                        "phonemes": phonemes,
                        "split": split,
                    }
                )

            if max_samples and len(data) >= max_samples:
                break

        if max_samples and len(data) >= max_samples:
            break

    print(f"Loaded {len(data)} TIMIT utterances")
    return data


def align_phonemes_to_frames(
    phonemes,
    sample_rate=16000,
    preprocessor_frame_shift=0.01,
    encoder_subsampling_factor=4,
):
    """
    Convert phoneme alignments to encoder frame indices.

    Returns:
        list[(frame_idx, phoneme)]
    """
    encoder_frame_shift = preprocessor_frame_shift * encoder_subsampling_factor
    frame_phonemes = []

    for phn in phonemes:
        start_seconds = phn["start"] / sample_rate
        end_seconds = phn["end"] / sample_rate

        start_frame = int(start_seconds / encoder_frame_shift)
        end_frame = int(end_seconds / encoder_frame_shift)
        mid_frame = (start_frame + end_frame) // 2

        frame_phonemes.append((mid_frame, phn["phoneme"]))

    return frame_phonemes


def reduce_dimensions(embeddings, method="pca", n_components=2, random_state=42):
    """
    Apply dimensionality reduction to embeddings.

    Args:
        embeddings: np.ndarray [N, D]
        method: 'pca', 'tsne', 'umap'
    """
    if method == "pca":
        reducer = PCA(n_components=n_components, random_state=random_state)
        reduced = reducer.fit_transform(embeddings)
        explained_var = reducer.explained_variance_ratio_
        return reduced, explained_var
    elif method == "tsne":
        reducer = TSNE(n_components=n_components, random_state=random_state, perplexity=30)
        reduced = reducer.fit_transform(embeddings)
        return reduced, None
    elif method == "umap":
        if not HAS_UMAP:
            raise ValueError("UMAP not available. Install with: pip install umap-learn")
        reducer = UMAP(
            n_components=n_components, random_state=random_state, n_neighbors=15, min_dist=0.1
        )
        reduced = reducer.fit_transform(embeddings)
        return reduced, None
    else:
        raise ValueError(f"Unknown method: {method}")


def create_class_colormap():
    """Color map for linguistic classes."""
    classes = list(LINGUISTIC_CLASSES.keys())
    n_cls = len(classes)
    palette = sns.color_palette("tab10", n_cls)
    colors = {cls: palette[i] for i, cls in enumerate(classes)}
    return colors, classes


def visualize_layer_clusters(
    class_embeddings_dict,
    output_dir,
    method="pca",
    n_components=2,
    mode="strong",
):
    """
    Visualize linguistic clusters per layer.

    Args:
        class_embeddings_dict: dict[layer_idx][class_name] -> np.ndarray[N, D]
        mode:
            - 'strong': all frame embeddings
            - 'simple': one centroid per class (per layer)
    """
    os.makedirs(output_dir, exist_ok=True)
    colors, classes = create_class_colormap()

    for layer_idx in tqdm(class_embeddings_dict.keys(), desc="Creating visualizations"):
        layer_data = class_embeddings_dict[layer_idx]

        # Build (possibly centroid) embeddings and labels
        all_embeddings = []
        all_labels = []

        for cls in classes:
            emb = layer_data.get(cls, None)
            if emb is None or len(emb) == 0:
                continue

            if mode == "simple":
                centroid = emb.mean(axis=0, keepdims=True)
                all_embeddings.append(centroid[0])
                all_labels.append(cls)
            else:  # strong
                all_embeddings.extend(emb)
                all_labels.extend([cls] * len(emb))

        if not all_embeddings:
            print(f"Warning: no embeddings for layer {layer_idx}, skipping...")
            continue

        all_embeddings = np.array(all_embeddings)

        # Reduce dimensions
        try:
            reduced, explained_var = reduce_dimensions(
                all_embeddings,
                method=method,
                n_components=n_components,
                random_state=42,
            )
        except Exception as e:
            print(f"Error reducing dimensions for layer {layer_idx}: {e}")
            continue

        # Plot
        if n_components == 2:
            fig, ax = plt.subplots(figsize=(10, 8))
        else:
            from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111, projection="3d")

        for cls in classes:
            mask = np.array(all_labels) == cls
            if not np.any(mask):
                continue
            if n_components == 2:
                ax.scatter(
                    reduced[mask, 0],
                    reduced[mask, 1],
                    c=[colors[cls]],
                    label=cls,
                    alpha=0.7,
                    s=40 if mode == "simple" else 15,
                )
            else:
                ax.scatter(
                    reduced[mask, 0],
                    reduced[mask, 1],
                    reduced[mask, 2],
                    c=[colors[cls]],
                    label=cls,
                    alpha=0.7,
                    s=40 if mode == "simple" else 15,
                )

        title_mode = "Centroids" if mode == "simple" else "All frames"
        ax.set_title(
            f"Layer {layer_idx} - Linguistic Clusters ({title_mode}, {method.upper()})",
            fontsize=14,
            fontweight="bold",
        )
        if n_components == 2:
            ax.set_xlabel(f"{method.upper()} 1")
            ax.set_ylabel(f"{method.upper()} 2")
        else:
            ax.set_xlabel(f"{method.upper()} 1")
            ax.set_ylabel(f"{method.upper()} 2")
            ax.set_zlabel(f"{method.upper()} 3")

        if explained_var is not None and n_components == 2:
            var_text = (
                f"Explained Var: {explained_var[0]:.2%} + "
                f"{explained_var[1]:.2%} = {sum(explained_var):.2%}"
            )
            ax.text(
                0.02,
                0.98,
                var_text,
                transform=ax.transAxes,
                va="top",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
            )

        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
        plt.tight_layout()

        mode_tag = "centroid" if mode == "simple" else "frames"
        out_path = os.path.join(
            output_dir, f"layer_{layer_idx}_linguistic_clusters_{mode_tag}_{method}.png"
        )
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved visualization for layer {layer_idx} to {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Visualize linguistic phoneme clusters across Conformer layers on TIMIT"
    )
    parser.add_argument(
        "--timit_root",
        type=str,
        required=True,
        help="Root directory of TIMIT dataset",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="stt_en_conformer_ctc_small.nemo",
        help="Path to Conformer CTC Small model (.nemo file)",
    )
    parser.add_argument(
        "--use_pretrained",
        action="store_true",
        help="Use pretrained model from HuggingFace (nvidia/stt_en_conformer_ctc_small)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./linguistic_cluster_results",
        help="Output directory for visualizations and summary",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Maximum number of TIMIT utterances to process",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="pca",
        choices=["pca", "tsne", "umap"],
        help="Dimensionality reduction method",
    )
    parser.add_argument(
        "--n_components",
        type=int,
        default=2,
        choices=[2, 3],
        help="Number of dimensions for visualization",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use",
    )
    parser.add_argument(
        "--sample_rate",
        type=int,
        default=16000,
        help="Audio sample rate to use / resample to",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="strong",
        choices=["strong", "simple"],
        help="Visualization mode: 'strong' = all frames, 'simple' = cluster centroids only",
    )

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load model
    print("Loading Conformer CTC Small model...")
    if args.use_pretrained:
        model = nemo_asr.models.EncDecCTCModelBPE.from_pretrained(
            "nvidia/stt_en_conformer_ctc_small"
        )
    else:
        if not os.path.exists(args.model_path):
            raise FileNotFoundError(f"Model file not found: {args.model_path}")
        model = nemo_asr.models.ASRModel.restore_from(args.model_path)

    print(f"Model loaded. Sample rate: {model.cfg.sample_rate}")

    extractor = PhonemeEmbeddingExtractor(model, device=args.device)

    # Only TIMIT phonemes that appear in our mapping
    target_phonemes = set(PHONEME_TO_CLASS.keys())
    print(f"Target phonemes (linguistic groups): {sorted(target_phonemes)}")

    print("\nLoading TIMIT dataset...")
    timit_data = load_timit_phonemes(
        args.timit_root,
        target_phonemes=target_phonemes,
        max_samples=args.max_samples,
    )
    if not timit_data:
        raise ValueError("No TIMIT utterances found matching the target phonemes.")

    # Collect embeddings per phoneme first
    print("\nExtracting phoneme embeddings from all layers...")
    phoneme_embeddings_all_layers = {
        layer_idx: defaultdict(list) for layer_idx in range(extractor.num_layers)
    }

    for item in tqdm(timit_data, desc="Processing utterances"):
        audio, sr = sf.read(item["audio_path"])

        # Resample if needed
        if sr != args.sample_rate:
            try:
                import librosa

                audio = librosa.resample(audio, orig_sr=sr, target_sr=args.sample_rate)
                sr = args.sample_rate
            except ImportError:
                print("Warning: librosa not available; skipping resampling.")

        audio_tensor = torch.tensor(audio, dtype=torch.float32)
        audio_length = torch.tensor(len(audio), dtype=torch.long)

        phoneme_frames = align_phonemes_to_frames(
            item["phonemes"],
            sample_rate=sr,
            preprocessor_frame_shift=0.01,
            encoder_subsampling_factor=4,
        )
        if not phoneme_frames:
            continue

        per_utt_emb = extractor.extract_phoneme_embeddings(
            audio_tensor,
            audio_length,
            phoneme_frames,
        )

        for layer_idx in range(extractor.num_layers):
            for phn, embs in per_utt_emb[layer_idx].items():
                phoneme_embeddings_all_layers[layer_idx][phn].extend(embs)

    # Convert per-phoneme -> per-class
    print("\nAggregating embeddings into linguistic classes...")
    class_embeddings_all_layers = {
        layer_idx: {cls: [] for cls in LINGUISTIC_CLASSES.keys()}
        for layer_idx in range(extractor.num_layers)
    }

    for layer_idx in range(extractor.num_layers):
        for phn, emb_list in phoneme_embeddings_all_layers[layer_idx].items():
            cls = PHONEME_TO_CLASS.get(phn, None)
            if cls is None:
                continue
            class_embeddings_all_layers[layer_idx][cls].extend(emb_list)

    # Convert lists to np arrays & log stats
    stats = {}
    for layer_idx in range(extractor.num_layers):
        layer_stats = {}
        for cls, emb_list in class_embeddings_all_layers[layer_idx].items():
            if emb_list:
                class_embeddings_all_layers[layer_idx][cls] = np.asarray(emb_list)
                layer_stats[cls] = int(len(emb_list))
            else:
                class_embeddings_all_layers[layer_idx][cls] = np.zeros((0, 0))
        stats[layer_idx] = layer_stats

    print("\nLinguistic class embedding counts per layer:")
    for layer_idx in range(extractor.num_layers):
        print(f"Layer {layer_idx}:")
        for cls, count in stats[layer_idx].items():
            print(f"  {cls}: {count}")

    # Visualize
    print(f"\nCreating visualizations using {args.method.upper()} in mode '{args.mode}'...")
    visualize_layer_clusters(
        class_embeddings_all_layers,
        args.output_dir,
        method=args.method,
        n_components=args.n_components,
        mode=args.mode,
    )

    # Save summary
    summary = {
        "num_layers": extractor.num_layers,
        "method": args.method,
        "n_components": args.n_components,
        "mode": args.mode,
        "linguistic_classes": list(LINGUISTIC_CLASSES.keys()),
        "class_counts_per_layer": stats,
    }
    summary_path = os.path.join(args.output_dir, "linguistic_cluster_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSummary saved to: {summary_path}")
    print(f"Visualizations saved to: {args.output_dir}")


if __name__ == "__main__":
    main()


