"""
evaluate.py
-----------
Loads a trained checkpoint and evaluates it on a held-out set (or any
folder following the standard layout), producing:
    - accuracy
    - per-class precision / recall / F1
    - macro F1
    - confusion matrix plot (saved as PNG)

Usage:
    python evaluate.py --checkpoint ./runs/exp1/best_model.pt \
        --dataset_root ./dataset --out_dir ./runs/exp1/eval
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
    classification_report,
)
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).resolve().parent.parent / "features"))
sys.path.append(str(Path(__file__).resolve().parent.parent / "models"))
from features import FeatureConfig
from dataset import scan_dataset, stratified_split, SERDataset, collate_variable_length, LABELS
from model import ModelConfig, CNNBiLSTM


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


@torch.no_grad()
def predict_loader(model, loader, device):
    all_preds, all_labels = [], []
    for batch in loader:
        if len(batch) == 4:
            feats, labels, lengths, mask = batch
        else:
            feats, labels, lengths = batch
        feats = feats.to(device)
        logits = model(feats)
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.numpy().tolist())
    return np.array(all_preds), np.array(all_labels)


def plot_confusion_matrix(cm, labels, out_path: Path):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black")

    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_training_curves(history_path: Path, out_path: Path):
    with open(history_path) as f:
        hist = json.load(f)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(hist["train_loss"], label="train")
    axes[0].plot(hist["val_loss"], label="val")
    axes[0].set_title("Loss"); axes[0].set_xlabel("epoch"); axes[0].legend()

    axes[1].plot(hist["train_f1"], label="train")
    axes[1].plot(hist["val_f1"], label="val")
    axes[1].set_title("Macro F1"); axes[1].set_xlabel("epoch"); axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--dataset_root", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="./eval_out")
    ap.add_argument("--val_frac", type=float, default=0.15,
                     help="Re-splits the dataset the same way as training (same seed) "
                          "so this evaluates on a held-out split, not train data.")
    ap.add_argument("--batch_size", type=int, default=32)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, feat_cfg, labels = load_checkpoint(args.checkpoint, device)

    items = scan_dataset(args.dataset_root, labels=labels)
    _, val_items = stratified_split(items, val_frac=args.val_frac)  # same seed as train.py default

    val_ds = SERDataset(val_items, feat_cfg, augment=False)
    collate_fn = None if feat_cfg.max_frames is not None else collate_variable_length
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    preds, trues = predict_loader(model, val_loader, device)

    acc = accuracy_score(trues, preds)
    precision, recall, f1, support = precision_recall_fscore_support(
        trues, preds, labels=list(range(len(labels))), zero_division=0
    )
    macro_f1 = f1.mean()

    print(f"Accuracy: {acc:.4f}")
    print(f"Macro F1: {macro_f1:.4f}\n")
    print(classification_report(trues, preds, target_names=labels, zero_division=0))

    cm = confusion_matrix(trues, preds, labels=list(range(len(labels))))
    plot_confusion_matrix(cm, labels, out_dir / "confusion_matrix.png")

    history_path = Path(args.checkpoint).parent / "history.json"
    if history_path.exists():
        plot_training_curves(history_path, out_dir / "training_curves.png")

    report = {
        "accuracy": acc,
        "macro_f1": float(macro_f1),
        "per_class": {
            labels[i]: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            } for i in range(len(labels))
        },
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved confusion matrix + metrics to {out_dir}")


if __name__ == "__main__":
    main()
