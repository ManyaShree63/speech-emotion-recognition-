"""
train.py
--------
Training script for the CNN-BiLSTM speech emotion recognizer.

Usage:
    python train.py --dataset_root ./dataset --epochs 20 --batch_size 32 \
        --out_dir ./runs/exp1

Includes:
    - Adam optimizer + ReduceLROnPlateau scheduler
    - class-weighted CrossEntropyLoss (handles imbalance; combine with the
      weighted sampler in dataset.py, or use only one of the two — using
      both is fine but can over-correct, see README)
    - early stopping on validation macro-F1
    - checkpointing (best + last)
    - automatic mixed precision (AMP) when CUDA is available
    - optional k-fold cross-validation (--kfold N)
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

sys.path.append(str(Path(__file__).resolve().parent.parent / "features"))
sys.path.append(str(Path(__file__).resolve().parent.parent / "models"))
from features import FeatureConfig
from dataset import (
    scan_dataset, stratified_split, SERDataset, make_weighted_sampler,
    compute_class_weights, collate_variable_length, LABELS, LABEL_TO_IDX,
)
from model import ModelConfig, CNNBiLSTM, count_parameters


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_epoch(model, loader, criterion, optimizer, device, scaler, train: bool):
    model.train() if train else model.eval()
    total_loss, all_preds, all_labels = 0.0, [], []

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch in loader:
            if len(batch) == 4:  # variable length collate
                feats, labels, lengths, mask = batch
            else:
                feats, labels, lengths = batch
            feats, labels = feats.to(device), labels.to(device)

            if train:
                optimizer.zero_grad()

            use_amp = scaler is not None
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(feats)
                loss = criterion(logits, labels)

            if train:
                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            total_loss += loss.item() * feats.size(0)
            preds = logits.argmax(dim=1).detach().cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.detach().cpu().numpy().tolist())

    avg_loss = total_loss / max(1, len(loader.dataset))
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return avg_loss, macro_f1, all_preds, all_labels


def train_one_run(
    train_items, val_items, feat_cfg, model_cfg, args, out_dir: Path, device
):
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = SERDataset(train_items, feat_cfg, augment=not args.no_augment, use_specaugment=not args.no_augment)
    val_ds = SERDataset(val_items, feat_cfg, augment=False)

    sampler = make_weighted_sampler(train_items) if args.weighted_sampler else None
    collate_fn = None if feat_cfg.max_frames is not None else collate_variable_length

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=sampler,
        shuffle=(sampler is None), num_workers=args.num_workers,
        collate_fn=collate_fn, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_fn,
    )

    class_weights = compute_class_weights(train_items).to(device) if args.class_weighting else None

    model = CNNBiLSTM(model_cfg).to(device)
    # trigger lazy-layer build with a dummy batch shaped like real data
    dummy = next(iter(train_loader))
    dummy_feats = dummy[0].to(device)
    with torch.no_grad():
        model(dummy_feats)
    model = model.to(device)
    print(f"Model parameters: {count_parameters(model):,}")

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )
    scaler = torch.cuda.amp.GradScaler() if (device.type == "cuda" and args.amp) else None

    best_f1 = -1.0
    best_state = None
    epochs_no_improve = 0
    history = {"train_loss": [], "val_loss": [], "train_f1": [], "val_f1": []}

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_f1, _, _ = run_epoch(model, train_loader, criterion, optimizer, device, scaler, train=True)
        val_loss, val_f1, _, _ = run_epoch(model, val_loader, criterion, optimizer, device, scaler, train=False)
        scheduler.step(val_f1)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["train_f1"].append(tr_f1)
        history["val_f1"].append(val_f1)

        print(f"Epoch {epoch:02d}/{args.epochs} | "
              f"train_loss={tr_loss:.4f} train_f1={tr_f1:.4f} | "
              f"val_loss={val_loss:.4f} val_f1={val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
            torch.save({
                "model_state": best_state,
                "model_cfg": model_cfg.__dict__,
                "feat_cfg": feat_cfg.__dict__,
                "labels": LABELS,
                "val_f1": best_f1,
            }, out_dir / "best_model.pt")
        else:
            epochs_no_improve += 1

        torch.save({
            "model_state": model.state_dict(),
            "model_cfg": model_cfg.__dict__,
            "feat_cfg": feat_cfg.__dict__,
            "labels": LABELS,
        }, out_dir / "last_model.pt")

        if epochs_no_improve >= args.patience:
            print(f"Early stopping at epoch {epoch} (no improvement for {args.patience} epochs).")
            break

    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    return best_f1, history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="./runs/exp1")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--no_augment", action="store_true")
    ap.add_argument("--weighted_sampler", action="store_true", default=True)
    ap.add_argument("--class_weighting", action="store_true", default=False,
                     help="If also using --weighted_sampler, consider disabling this "
                          "to avoid double-correcting for imbalance.")
    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--kfold", type=int, default=0, help="0 disables k-fold; e.g. 5 for 5-fold CV")
    ap.add_argument("--max_frames", type=int, default=300)
    args = ap.parse_args()

    device = get_device()
    print("Device:", device)

    feat_cfg = FeatureConfig(max_frames=args.max_frames)
    model_cfg = ModelConfig(n_classes=len(LABELS))

    items = scan_dataset(args.dataset_root, labels=LABELS)
    if len(items) == 0:
        raise RuntimeError(f"No data found under {args.dataset_root}")
    print(f"Total samples: {len(items)}")

    out_dir = Path(args.out_dir)

    if args.kfold and args.kfold > 1:
        paths = np.array([p for p, _ in items])
        labels = np.array([LABEL_TO_IDX[l] for _, l in items])
        skf = StratifiedKFold(n_splits=args.kfold, shuffle=True, random_state=42)
        fold_scores = []
        for fold, (tr_idx, va_idx) in enumerate(skf.split(paths, labels)):
            print(f"\n=== Fold {fold + 1}/{args.kfold} ===")
            tr_items = [(paths[i], LABELS[labels[i]]) for i in tr_idx]
            va_items = [(paths[i], LABELS[labels[i]]) for i in va_idx]
            fold_dir = out_dir / f"fold_{fold + 1}"
            best_f1, _ = train_one_run(tr_items, va_items, feat_cfg, model_cfg, args, fold_dir, device)
            fold_scores.append(best_f1)
        print(f"\nK-fold macro-F1 scores: {fold_scores}")
        print(f"Mean: {np.mean(fold_scores):.4f}  Std: {np.std(fold_scores):.4f}")
    else:
        train_items, val_items = stratified_split(items, val_frac=args.val_frac)
        print(f"Train: {len(train_items)}  Val: {len(val_items)}")
        train_one_run(train_items, val_items, feat_cfg, model_cfg, args, out_dir, device)


if __name__ == "__main__":
    main()
