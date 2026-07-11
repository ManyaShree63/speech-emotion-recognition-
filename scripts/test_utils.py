"""
test_utils.py
-------------
Unit tests for the feature extractor and dataset utilities.
Run with:  pytest test_utils.py -v
(no real audio files needed — uses synthetic sine waves / temp wav files)
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.append(str(Path(__file__).resolve().parent.parent / "features"))
from features import FeatureConfig, extract_features, pad_or_truncate, time_shift, add_noise, spec_augment
from dataset import scan_dataset, stratified_split, make_weighted_sampler, compute_class_weights, LABEL_TO_IDX


def synthetic_wave(duration=1.0, sr=16000, freq=220.0):
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32), sr


# ---------------------------------------------------------------------------
# Feature extraction tests
# ---------------------------------------------------------------------------
def test_extract_features_shape():
    y, sr = synthetic_wave()
    cfg = FeatureConfig(max_frames=100)
    feat = extract_features(y, sr, cfg)
    assert feat.shape[0] == 100
    # 13 mfcc + 13 delta + 13 delta2 = 39 (deltas on by default, no chroma/contrast)
    assert feat.shape[1] == 39


def test_extract_features_with_chroma_contrast():
    y, sr = synthetic_wave()
    cfg = FeatureConfig(max_frames=50, use_chroma=True, use_contrast=True)
    feat = extract_features(y, sr, cfg)
    # 39 (mfcc+deltas) + 12 (chroma) + 7 (contrast) = 58
    assert feat.shape[1] == 39 + 12 + 7


def test_pad_or_truncate_pads():
    x = np.ones((10, 5), dtype=np.float32)
    out = pad_or_truncate(x, 20)
    assert out.shape == (20, 5)
    assert np.all(out[10:] == 0)


def test_pad_or_truncate_truncates():
    x = np.ones((30, 5), dtype=np.float32)
    out = pad_or_truncate(x, 20)
    assert out.shape == (20, 5)


def test_normalization_zero_mean():
    y, sr = synthetic_wave()
    cfg = FeatureConfig(max_frames=None)
    feat = extract_features(y, sr, cfg)
    # per-utterance normalized -> mean should be ~0, std ~1 (ignoring pad rows, none here)
    assert abs(feat.mean()) < 1e-1


# ---------------------------------------------------------------------------
# Augmentation tests
# ---------------------------------------------------------------------------
def test_time_shift_preserves_length():
    y, sr = synthetic_wave()
    shifted = time_shift(y, sr, max_shift_frac=0.2)
    assert shifted.shape == y.shape


def test_add_noise_changes_signal():
    y, sr = synthetic_wave()
    noisy = add_noise(y, sr, snr_db_range=(5, 5))
    assert noisy.shape == y.shape
    assert not np.allclose(noisy, y)


def test_spec_augment_masks_region():
    feat = np.ones((50, 39), dtype=np.float32)
    masked = spec_augment(feat, time_mask_pct=0.2, freq_mask_pct=0.2)
    assert masked.shape == feat.shape
    assert (masked == 0).sum() > 0  # something got masked
    assert not np.array_equal(masked, feat)


# ---------------------------------------------------------------------------
# Dataset utility tests (using temp wav files on disk)
# ---------------------------------------------------------------------------
@pytest.fixture
def fake_dataset(tmp_path):
    """Builds dataset_root/<source>/<emotion>/<speaker>/file.wav layout."""
    root = tmp_path / "dataset"
    labels_counts = {"neutral": 3, "happy": 1, "sad": 2, "angry": 4}
    for label, n in labels_counts.items():
        for i in range(n):
            d = root / "ravdess" / label / "actor_01"
            d.mkdir(parents=True, exist_ok=True)
            y, sr = synthetic_wave(duration=0.5)
            sf.write(str(d / f"{label}_{i}.wav"), y, sr)
    return str(root), labels_counts


def test_scan_dataset(fake_dataset):
    root, labels_counts = fake_dataset
    items = scan_dataset(root, labels=list(labels_counts.keys()))
    assert len(items) == sum(labels_counts.values())
    found_labels = {label for _, label in items}
    assert found_labels == set(labels_counts.keys())


def test_stratified_split_keeps_all_classes(fake_dataset):
    root, labels_counts = fake_dataset
    items = scan_dataset(root, labels=list(labels_counts.keys()))
    train, val = stratified_split(items, val_frac=0.3)
    assert len(train) + len(val) == len(items)
    train_labels = {l for _, l in train}
    val_labels = {l for _, l in val}
    # every class with >=2 samples should appear in both splits
    for label, n in labels_counts.items():
        if n >= 2:
            assert label in val_labels


def test_compute_class_weights_inverse_frequency(fake_dataset):
    root, labels_counts = fake_dataset
    items = scan_dataset(root, labels=list(labels_counts.keys()))
    weights = compute_class_weights(items)
    # class with fewest samples ("happy", n=1) should get the highest weight
    happy_idx = LABEL_TO_IDX["happy"]
    assert weights[happy_idx] == weights.max()


def test_weighted_sampler_length(fake_dataset):
    root, labels_counts = fake_dataset
    items = scan_dataset(root, labels=list(labels_counts.keys()))
    sampler = make_weighted_sampler(items)
    assert len(sampler) == len(items)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
