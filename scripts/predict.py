"""
predict.py
----------
Command-line inference for a single WAV file.

Usage:
    python predict.py --checkpoint ./runs/exp1/best_model.pt --wav ./sample.wav

Output:
    Predicted emotion label + per-class probabilities.
"""
import argparse
import sys
from pathlib import Path

import librosa
import numpy as np
import torch
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parent.parent / "features"))
sys.path.append(str(Path(__file__).resolve().parent.parent / "models"))
from features import extract_features
from model import CNNBiLSTM, ModelConfig
from features import FeatureConfig


def load_checkpoint(checkpoint_path: str, device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    feat_cfg = FeatureConfig(**ckpt["feat_cfg"])
    model_cfg = ModelConfig(**ckpt["model_cfg"])
    labels = ckpt["labels"]

    model = CNNBiLSTM(model_cfg).to(device)
    dummy = torch.randn(2, 1, feat_cfg.max_frames or 300, 39).to(device)
    with torch.no_grad():
        model(dummy)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, feat_cfg, labels


def predict_file(wav_path: str, checkpoint_path: str, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, feat_cfg, labels = load_checkpoint(checkpoint_path, device)

    y, sr = librosa.load(wav_path, sr=feat_cfg.sr, mono=True)
    feat = extract_features(y, sr, feat_cfg)
    feat_tensor = torch.from_numpy(feat).unsqueeze(0).unsqueeze(0).to(device)  # (1,1,T,C)

    with torch.no_grad():
        logits = model(feat_tensor)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]

    pred_idx = int(np.argmax(probs))
    return labels[pred_idx], {labels[i]: float(probs[i]) for i in range(len(labels))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--wav", type=str, required=True)
    args = ap.parse_args()

    label, probs = predict_file(args.wav, args.checkpoint)
    print(f"Predicted emotion: {label}\n")
    print("Class probabilities:")
    for k, v in sorted(probs.items(), key=lambda x: -x[1]):
        print(f"  {k:10s}: {v:.4f}")


if __name__ == "__main__":
    main()
