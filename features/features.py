"""
features.py
-----------
Feature extraction + augmentation utilities for speech emotion recognition.

Feature representation:
    - 13 MFCCs + delta + delta-delta  -> 39 coefficients per frame (core)
    - optional: chroma (12) and spectral contrast (7) appended per-frame
    - returned as a (n_frames, n_coeffs) matrix (channel dim added by the
      Dataset class), so the CNN can slide over time.

Augmentations (applied to the raw waveform, BEFORE feature extraction):
    - time_shift
    - pitch_shift
    - add_noise
    - spec_augment (applied AFTER feature extraction, masks time/freq bins)

All augmentation functions are toggleable / independent so you can compose
whichever subset you want in the Dataset.
"""
from dataclasses import dataclass
import numpy as np
import librosa


@dataclass
class FeatureConfig:
    sr: int = 16000
    n_mfcc: int = 13
    n_fft: int = 400          # 25ms at 16kHz
    hop_length: int = 160     # 10ms at 16kHz
    use_deltas: bool = True
    use_chroma: bool = False
    use_contrast: bool = False
    max_frames: int | None = 300  # pad/truncate frames; None = variable length


def extract_features(y: np.ndarray, sr: int, cfg: FeatureConfig) -> np.ndarray:
    """Return features as shape (n_frames, n_coeffs), float32."""
    if sr != cfg.sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=cfg.sr)
        sr = cfg.sr

    mfcc = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=cfg.n_mfcc, n_fft=cfg.n_fft, hop_length=cfg.hop_length
    )  # (n_mfcc, T)

    feats = [mfcc]
    if cfg.use_deltas:
        d1 = librosa.feature.delta(mfcc, order=1)
        d2 = librosa.feature.delta(mfcc, order=2)
        feats += [d1, d2]

    if cfg.use_chroma:
        chroma = librosa.feature.chroma_stft(
            y=y, sr=sr, n_fft=cfg.n_fft, hop_length=cfg.hop_length
        )
        feats.append(chroma)

    if cfg.use_contrast:
        contrast = librosa.feature.spectral_contrast(
            y=y, sr=sr, n_fft=cfg.n_fft, hop_length=cfg.hop_length
        )
        feats.append(contrast)

    feat_mat = np.concatenate(feats, axis=0)  # (C, T)
    feat_mat = feat_mat.T.astype(np.float32)  # (T, C)

    # per-utterance normalization (zero mean, unit var) — stabilizes training
    mean = feat_mat.mean(axis=0, keepdims=True)
    std = feat_mat.std(axis=0, keepdims=True) + 1e-6
    feat_mat = (feat_mat - mean) / std

    if cfg.max_frames is not None:
        feat_mat = pad_or_truncate(feat_mat, cfg.max_frames)

    return feat_mat


def pad_or_truncate(feat_mat: np.ndarray, max_frames: int) -> np.ndarray:
    t, c = feat_mat.shape
    if t == max_frames:
        return feat_mat
    if t > max_frames:
        return feat_mat[:max_frames]
    pad = np.zeros((max_frames - t, c), dtype=feat_mat.dtype)
    return np.concatenate([feat_mat, pad], axis=0)


# ---------------------------------------------------------------------------
# Waveform augmentations
# ---------------------------------------------------------------------------
def time_shift(y: np.ndarray, sr: int, max_shift_frac: float = 0.2, rng=None) -> np.ndarray:
    rng = rng or np.random
    shift_amt = int(len(y) * rng.uniform(-max_shift_frac, max_shift_frac))
    return np.roll(y, shift_amt)


def pitch_shift(y: np.ndarray, sr: int, max_semitones: float = 2.0, rng=None) -> np.ndarray:
    rng = rng or np.random
    n_steps = rng.uniform(-max_semitones, max_semitones)
    return librosa.effects.pitch_shift(y, sr=sr, n_steps=n_steps)


def add_noise(y: np.ndarray, sr: int, snr_db_range=(10, 30), rng=None) -> np.ndarray:
    rng = rng or np.random
    snr_db = rng.uniform(*snr_db_range)
    sig_power = np.mean(y ** 2) + 1e-12
    noise_power = sig_power / (10 ** (snr_db / 10))
    noise = rng.normal(0, np.sqrt(noise_power), size=y.shape)
    return (y + noise).astype(np.float32)


def spec_augment(feat_mat: np.ndarray, time_mask_pct=0.1, freq_mask_pct=0.1, rng=None) -> np.ndarray:
    """feat_mat shape (T, C). Masks a random contiguous block of frames
    and a random contiguous block of feature channels with zeros."""
    rng = rng or np.random
    feat_mat = feat_mat.copy()
    t, c = feat_mat.shape

    t_mask = max(1, int(t * time_mask_pct))
    t0 = rng.randint(0, max(1, t - t_mask))
    feat_mat[t0:t0 + t_mask, :] = 0.0

    c_mask = max(1, int(c * freq_mask_pct))
    c0 = rng.randint(0, max(1, c - c_mask))
    feat_mat[:, c0:c0 + c_mask] = 0.0

    return feat_mat


AUGMENTATIONS_WAVEFORM = {
    "time_shift": time_shift,
    "pitch_shift": pitch_shift,
    "add_noise": add_noise,
}
