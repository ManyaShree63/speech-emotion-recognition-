"""
dataset.py
----------
PyTorch Dataset for on-the-fly loading + augmentation + feature extraction,
plus a collate function for variable-length sequences (used only if you
set FeatureConfig.max_frames = None), and weighted-sampler helpers for
class imbalance.

Expected folder layout (see data/organize_datasets.py):
    dataset/<source>/<emotion>/<speaker>/*.wav
"""
import random
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
import librosa
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent / "features"))
from features import (
    FeatureConfig, extract_features, spec_augment,
    time_shift, pitch_shift, add_noise,
)

LABELS = ["neutral", "happy", "sad", "angry"]
LABEL_TO_IDX = {l: i for i, l in enumerate(LABELS)}


def scan_dataset(root_dir: str, labels: List[str] = LABELS) -> List[Tuple[str, str]]:
    """Returns list of (wav_path, label) for every file whose emotion folder
    is in `labels`. Works across ravdess/ and tess/ subfolders."""
    root = Path(root_dir)
    items = []
    for wav_path in root.rglob("*.wav"):
        emotion = wav_path.parent.parent.name  # .../<emotion>/<speaker>/file.wav
        if emotion in labels:
            items.append((str(wav_path), emotion))
    return items


def stratified_split(items: List[Tuple[str, str]], val_frac: float = 0.15, seed: int = 42):
    """Simple per-class random split so train/val have similar class balance."""
    rng = random.Random(seed)
    by_label = {}
    for path, label in items:
        by_label.setdefault(label, []).append(path)

    train, val = [], []
    for label, paths in by_label.items():
        paths = paths[:]
        rng.shuffle(paths)
        n_val = max(1, int(len(paths) * val_frac))
        val += [(p, label) for p in paths[:n_val]]
        train += [(p, label) for p in paths[n_val:]]
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


class SERDataset(Dataset):
    def __init__(
        self,
        items: List[Tuple[str, str]],
        feat_cfg: FeatureConfig,
        augment: bool = False,
        aug_prob: float = 0.5,
        use_specaugment: bool = False,
        label_to_idx: dict = None,
    ):
        self.items = items
        self.feat_cfg = feat_cfg
        self.augment = augment
        self.aug_prob = aug_prob
        self.use_specaugment = use_specaugment
        self.label_to_idx = label_to_idx or LABEL_TO_IDX

    def __len__(self):
        return len(self.items)

    def _maybe_augment_waveform(self, y: np.ndarray, sr: int, rng) -> np.ndarray:
        if not self.augment:
            return y
        if rng.random() < self.aug_prob:
            y = time_shift(y, sr, rng=np.random)
        if rng.random() < self.aug_prob:
            y = pitch_shift(y, sr, rng=np.random)
        if rng.random() < self.aug_prob:
            y = add_noise(y, sr, rng=np.random)
        return y

    def __getitem__(self, idx):
        path, label = self.items[idx]
        y, sr = librosa.load(path, sr=self.feat_cfg.sr, mono=True)

        rng = random.Random()
        y = self._maybe_augment_waveform(y, sr, rng)

        feat = extract_features(y, sr, self.feat_cfg)  # (T, C)

        if self.augment and self.use_specaugment and rng.random() < self.aug_prob:
            feat = spec_augment(feat)

        feat_tensor = torch.from_numpy(feat).unsqueeze(0)  # (1, T, C) -> channel-first
        label_idx = self.label_to_idx[label]
        length = feat.shape[0]
        return feat_tensor, label_idx, length


def collate_variable_length(batch):
    """Use only when FeatureConfig.max_frames is None (truly variable length).
    Pads to the max length in the batch and returns a length mask."""
    feats, labels, lengths = zip(*batch)
    max_t = max(lengths)
    c = feats[0].shape[-1]

    padded = torch.zeros(len(feats), 1, max_t, c)
    mask = torch.zeros(len(feats), max_t, dtype=torch.bool)
    for i, f in enumerate(feats):
        t = f.shape[1]
        padded[i, :, :t, :] = f
        mask[i, :t] = True

    labels = torch.tensor(labels, dtype=torch.long)
    lengths = torch.tensor(lengths, dtype=torch.long)
    return padded, labels, lengths, mask


def make_weighted_sampler(items: List[Tuple[str, str]], label_to_idx: dict = None) -> WeightedRandomSampler:
    """Inverse-frequency class weighting for imbalanced datasets."""
    label_to_idx = label_to_idx or LABEL_TO_IDX
    labels = [label_to_idx[l] for _, l in items]
    counts = np.bincount(labels, minlength=len(label_to_idx))
    counts = np.maximum(counts, 1)
    class_weights = 1.0 / counts
    sample_weights = [class_weights[l] for l in labels]
    return WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)


def compute_class_weights(items: List[Tuple[str, str]], label_to_idx: dict = None) -> torch.Tensor:
    """For use directly in nn.CrossEntropyLoss(weight=...)."""
    label_to_idx = label_to_idx or LABEL_TO_IDX
    labels = [label_to_idx[l] for _, l in items]
    counts = np.bincount(labels, minlength=len(label_to_idx))
    counts = np.maximum(counts, 1)
    weights = counts.sum() / (len(counts) * counts)
    return torch.tensor(weights, dtype=torch.float32)


def build_dataloaders(
    dataset_root: str,
    feat_cfg: FeatureConfig,
    batch_size: int = 32,
    val_frac: float = 0.15,
    use_weighted_sampler: bool = True,
    augment_train: bool = True,
    num_workers: int = 2,
    labels: List[str] = LABELS,
):
    items = scan_dataset(dataset_root, labels=labels)
    if len(items) == 0:
        raise RuntimeError(f"No wav files found under {dataset_root} for labels {labels}")

    train_items, val_items = stratified_split(items, val_frac=val_frac)

    train_ds = SERDataset(train_items, feat_cfg, augment=augment_train, use_specaugment=augment_train)
    val_ds = SERDataset(val_items, feat_cfg, augment=False)

    sampler = None
    shuffle = True
    if use_weighted_sampler:
        sampler = make_weighted_sampler(train_items)
        shuffle = False  # sampler and shuffle are mutually exclusive

    collate_fn = None if feat_cfg.max_frames is not None else collate_variable_length

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=sampler, shuffle=shuffle,
        num_workers=num_workers, collate_fn=collate_fn, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=collate_fn,
    )
    class_weights = compute_class_weights(train_items)
    return train_loader, val_loader, class_weights, train_items, val_items
