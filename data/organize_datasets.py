"""
organize_datasets.py
---------------------
Downloads/locates RAVDESS and TESS datasets and reorganizes them into a
standard folder layout:

    dataset/
        ravdess/<emotion>/<speaker>/file.wav
        tess/<emotion>/<speaker>/file.wav

RAVDESS filenames encode metadata as:
    03-01-06-01-02-01-12.wav
    modality-vocal_channel-EMOTION-intensity-statement-repetition-actor
    (we only use audio-only, speech files: modality==03, vocal_channel==01)

RAVDESS emotion codes:
    01 neutral, 02 calm, 03 happy, 04 sad, 05 angry, 06 fearful,
    07 disgust, 08 surprised

TESS filenames encode emotion as the last part of the name, e.g.
    OAF_back_angry.wav, YAF_wagon_neutral.wav, ...

Both datasets are mapped down to a COMMON_LABELS set. Extra emotions
(fear, disgust, surprise, calm) are kept under their own folders too,
so you can widen COMMON_LABELS later without re-downloading anything.

Usage:
    python organize_datasets.py \
        --ravdess_zip /path/to/Audio_Speech_Actors_01-24.zip \
        --tess_dir /path/to/TESS_Toronto_emotional_speech_set \
        --out_dir ./dataset --resample 16000

If you already have the raw folders extracted, point --ravdess_dir /
--tess_dir at them directly instead of a zip.

Notes on downloading:
    Anthropic's sandboxed tool environment has no general internet access,
    so this script does NOT hardcode a hidden download URL. Instead it:
      1) accepts a local zip/dir you already downloaded (recommended,
         since both datasets require you to accept usage terms on
         Zenodo / Kaggle / the University of Toronto page), or
      2) accepts a --url to fetch a zip yourself with requests, if your
         environment does have internet access.

    RAVDESS is hosted on Zenodo (search "RAVDESS Zenodo").
    TESS is hosted on Borealis / U of Toronto (search "TESS Toronto
    emotional speech set").
"""
import argparse
import os
import re
import shutil
import zipfile
from pathlib import Path

import soundfile as sf
import librosa
import numpy as np

# ---------------------------------------------------------------------------
# Label maps
# ---------------------------------------------------------------------------
COMMON_LABELS = {"neutral", "happy", "sad", "angry"}

RAVDESS_CODE_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

TESS_KEYWORD_MAP = {
    "neutral": "neutral",
    "happy": "happy",
    "sad": "sad",
    "angry": "angry",
    "fear": "fearful",
    "disgust": "disgust",
    "ps": "surprised",   # TESS uses "ps" for "pleasant surprise"
    "surprise": "surprised",
}


def maybe_download(url: str, dest_zip: str):
    """Optional helper: only works if the runtime environment has internet
    access. Left as a small utility rather than something called by default."""
    import urllib.request
    print(f"Downloading {url} -> {dest_zip}")
    urllib.request.urlretrieve(url, dest_zip)


def unzip(zip_path: str, out_dir: str):
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(out_dir)


def check_and_maybe_resample(src_path: Path, dst_path: Path, target_sr: int | None):
    """Integrity checks: readable, mono/converted-to-mono, plausible duration.
    Optionally resamples to target_sr and always writes mono."""
    try:
        y, sr = librosa.load(str(src_path), sr=None, mono=True)
    except Exception as e:
        print(f"  [SKIP] Could not read {src_path}: {e}")
        return False

    duration = len(y) / sr
    if duration < 0.2 or duration > 15.0:
        print(f"  [WARN] Unusual duration {duration:.2f}s for {src_path.name} (kept anyway)")

    if target_sr and sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst_path), y, sr)
    return True


def organize_ravdess(ravdess_dir: str, out_root: Path, target_sr: int | None):
    ravdess_dir = Path(ravdess_dir)
    wav_files = list(ravdess_dir.rglob("*.wav"))
    print(f"Found {len(wav_files)} RAVDESS wav files")
    n_ok = 0
    for wav in wav_files:
        parts = wav.stem.split("-")
        if len(parts) != 7:
            continue
        modality, vocal_channel, emotion_code, _intensity, _stmt, _rep, actor = parts
        if modality != "03" or vocal_channel != "01":
            continue  # keep audio-only speech clips
        emotion = RAVDESS_CODE_MAP.get(emotion_code)
        if emotion is None:
            continue
        speaker = f"actor_{actor}"
        dst = out_root / "ravdess" / emotion / speaker / wav.name
        if check_and_maybe_resample(wav, dst, target_sr):
            n_ok += 1
    print(f"RAVDESS organized: {n_ok} files")


def organize_tess(tess_dir: str, out_root: Path, target_sr: int | None):
    tess_dir = Path(tess_dir)
    wav_files = list(tess_dir.rglob("*.wav"))
    print(f"Found {len(wav_files)} TESS wav files")
    n_ok = 0
    for wav in wav_files:
        stem_lower = wav.stem.lower()
        emotion = None
        for kw, label in TESS_KEYWORD_MAP.items():
            if re.search(rf"(^|_){kw}($|_)", stem_lower):
                emotion = label
                break
        if emotion is None:
            continue
        # speaker encoded as prefix, e.g. OAF / YAF (older/younger actress female)
        speaker = stem_lower.split("_")[0]
        dst = out_root / "tess" / emotion / speaker / wav.name
        if check_and_maybe_resample(wav, dst, target_sr):
            n_ok += 1
    print(f"TESS organized: {n_ok} files")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ravdess_zip", type=str, default=None)
    ap.add_argument("--ravdess_dir", type=str, default=None)
    ap.add_argument("--tess_zip", type=str, default=None)
    ap.add_argument("--tess_dir", type=str, default=None)
    ap.add_argument("--out_dir", type=str, default="./dataset")
    ap.add_argument("--resample", type=int, default=16000,
                     help="Target sample rate, 0 to disable resampling")
    args = ap.parse_args()

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    target_sr = args.resample if args.resample > 0 else None

    work_dir = Path("./_raw_extracted")
    work_dir.mkdir(exist_ok=True)

    ravdess_src = args.ravdess_dir
    if args.ravdess_zip:
        dest = work_dir / "ravdess_raw"
        unzip(args.ravdess_zip, str(dest))
        ravdess_src = str(dest)

    tess_src = args.tess_dir
    if args.tess_zip:
        dest = work_dir / "tess_raw"
        unzip(args.tess_zip, str(dest))
        tess_src = str(dest)

    if ravdess_src:
        organize_ravdess(ravdess_src, out_root, target_sr)
    else:
        print("No RAVDESS source given (--ravdess_zip / --ravdess_dir), skipping.")

    if tess_src:
        organize_tess(tess_src, out_root, target_sr)
    else:
        print("No TESS source given (--tess_zip / --tess_dir), skipping.")

    print("\nDone. Folder layout under:", out_root.resolve())


if __name__ == "__main__":
    main()
