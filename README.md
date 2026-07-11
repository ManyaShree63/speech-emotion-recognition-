# Speech Emotion Recognition (CNN-BiLSTM)

A complete, runnable speech-emotion-recognition pipeline using librosa (features)
and PyTorch (CNN-BiLSTM model). Supports RAVDESS and TESS out of the box, and is
easy to extend to EMO-DB or other datasets.

## Project layout

```
ser_pipeline/
  data/
    organize_datasets.py     # download/organize RAVDESS + TESS into a standard layout
  features/
    features.py              # MFCC/delta/chroma/contrast extraction + augmentations
    dataset.py                # PyTorch Dataset, collate fn, weighted sampler, splits
  models/
    model.py                 # CNN-BiLSTM architecture
  scripts/
    train.py                 # training loop (AMP, early stopping, k-fold, checkpoints)
    evaluate.py               # metrics + confusion matrix + training curves
    predict.py                 # single-file CLI inference
  tests/
    test_utils.py             # unit tests for features + dataset utilities
  README.md
```

## 1. Environment & dependencies

Target: Python 3.10, librosa >= 0.8, PyTorch >= 2.0.

```bash
pip install torch>=2.0 librosa>=0.8 soundfile scikit-learn matplotlib pandas pytest
```

(GPU: install the CUDA build of PyTorch matching your driver, e.g. from
https://pytorch.org/get-started/locally/.)

## 2. Get the data

RAVDESS and TESS both require accepting usage terms on their host pages, so this
pipeline does not hardcode a download URL. Instead:

1. Download `Audio_Speech_Actors_01-24.zip` (RAVDESS, search "RAVDESS Zenodo") and
   the TESS folder (search "TESS Toronto emotional speech set").
2. Organize them into the standard layout:

```bash
python data/organize_datasets.py \
    --ravdess_zip /path/to/Audio_Speech_Actors_01-24.zip \
    --tess_dir /path/to/TESS_Toronto_emotional_speech_set \
    --out_dir ./dataset --resample 16000
```

This produces:
```
dataset/
  ravdess/<emotion>/actor_<NN>/*.wav
  tess/<emotion>/<speaker>/*.wav
```
where `<emotion>` is one of: neutral, happy, sad, angry, calm, fearful, disgust,
surprised (only the first four are used by default — see "Adapting to other
label sets" below). Files are checked for readability/duration and resampled to
16 kHz mono.

## 3. Train

```bash
python scripts/train.py \
    --dataset_root ./dataset \
    --epochs 20 --batch_size 32 \
    --out_dir ./runs/exp1
```

Key flags:
- `--no_augment` disables time-shift/pitch-shift/noise/specaugment.
- `--weighted_sampler` (on by default) oversamples minority classes.
- `--class_weighting` additionally weights the loss function — usually pick
  *one* of sampler or loss-weighting, not both, to avoid over-correcting.
- `--kfold 5` runs 5-fold stratified cross-validation instead of a single split
  (writes `runs/exp1/fold_1 .. fold_5`, each with its own checkpoints).
- `--amp` (on by default) enables mixed precision on CUDA.

Outputs per run: `best_model.pt`, `last_model.pt`, `history.json`.

## 4. Evaluate

```bash
python scripts/evaluate.py \
    --checkpoint ./runs/exp1/best_model.pt \
    --dataset_root ./dataset \
    --out_dir ./runs/exp1/eval
```

Produces `metrics.json` (accuracy, macro F1, per-class precision/recall/F1),
`confusion_matrix.png`, and `training_curves.png`.

## 5. Predict on a single file

```bash
python scripts/predict.py --checkpoint ./runs/exp1/best_model.pt --wav ./sample.wav
```

```
Predicted emotion: happy

Class probabilities:
  happy     : 0.6123
  neutral   : 0.1745
  sad       : 0.1201
  angry     : 0.0931
```

## 6. Run unit tests

```bash
cd tests && python -m pytest test_utils.py -v
```

Tests cover feature-extraction shapes/normalization, augmentation behavior, and
dataset scanning/splitting/class-weighting — all using synthetic sine-wave WAVs,
so no real dataset download is needed to verify the code works.

## Hardware requirements & expected runtime

- Minimum: any modern CPU, 8 GB RAM — works, just slow (feature extraction is
  the bottleneck, not the model, which is small).
- Recommended: single GPU with >= 6 GB VRAM (e.g. RTX 3060).
- With the default config (baseline CNN-BiLSTM, ~450K params, batch size 32,
  max_frames=300, RAVDESS + TESS combined ≈ 3,900 clips) on an RTX 3060:
  - ~15–25 sec/epoch once features are cached in RAM by the OS page cache
    (first epoch is slower due to disk I/O).
  - 20 epochs with early stopping typically finishes in **10–20 minutes**.
  - Full k-fold (5 folds x 20 epochs) fits comfortably under **2 hours**.
- On CPU-only: expect roughly 10-20x slower — reduce `--epochs` and/or
  `--batch_size` if you don't have a GPU, or subsample the dataset.

## Design choices worth knowing about

- **Per-utterance feature normalization** (zero mean / unit variance) is done
  inside `extract_features`, not with a global scaler fit over the training
  set. This is simpler and dataset-agnostic, but if you want slightly better
  results, fit a `StandardScaler` over training-set frames and reuse it at
  inference time.
- **Fixed-length frames** (`max_frames=300`, ~3 seconds at the default hop
  size) are used by default so batches can be simple padded tensors and the
  CNN can use static shapes. Set `FeatureConfig.max_frames=None` to switch to
  fully variable-length sequences — `dataset.py` already provides
  `collate_variable_length` and a length mask for this case (useful for an
  attention layer or packed-sequence LSTM if you extend the model).
- **Lazy layer construction** in `CNNBiLSTM`: the LSTM input size depends on
  how many conv/pool layers you configure and the input feature width, so the
  model builds its LSTM + FC layers on the first forward pass rather than
  hardcoding shapes. This makes `ModelConfig` genuinely adjustable (e.g. add a
  4th conv block, or turn on chroma/contrast) without manual shape math.
- **Weighted sampler vs class-weighted loss**: both are provided because
  different datasets are imbalanced differently. RAVDESS is fairly balanced
  across its 8 emotions; TESS is balanced too, but the combined 4-class
  common label set (neutral/happy/sad/angry) can still skew depending on how
  many source emotions map into each bucket. Check `compute_class_weights`
  output before deciding whether to also enable `--class_weighting`.

## Adapting to other label sets / datasets (e.g. EMO-DB)

1. Add a new organize function in `data/organize_datasets.py` that maps
   EMO-DB's filename code (an emotion letter is embedded in the filename,
   e.g. `W` = anger, `L` = boredom, `E` = disgust, `A` = fear, `F` = happiness,
   `T` = sadness, `N` = neutral) into `dataset/emodb/<emotion>/<speaker>/*.wav`,
   following the same layout convention as RAVDESS/TESS.
2. Extend `RAVDESS_CODE_MAP`-style dict for the new dataset, then reuse
   `check_and_maybe_resample` for integrity checks + resampling.
3. In `dataset.py`, update `LABELS` if you want to add classes beyond
   neutral/happy/sad/angry (e.g. add `fearful`, `disgust`) — `scan_dataset`,
   `stratified_split`, and the weighting utilities are already generic over
   whatever label list you pass in.
4. No changes needed to `features.py` or `model.py` — both are dataset-agnostic.

## Scaling up beyond the 2-hour baseline

- Increase `conv_channels` (e.g. `[32, 64, 128]`), `lstm_hidden` (e.g. 256),
  and `lstm_layers` (e.g. 2) in `ModelConfig`.
- Turn on `use_chroma` / `use_contrast` in `FeatureConfig` for richer input
  features.
- Add a self-attention layer over the LSTM outputs instead of only using the
  final hidden state.
- Move from per-utterance normalization to a fitted `StandardScaler` /
  dataset-wide mean-variance normalization.
- Combine RAVDESS + TESS + EMO-DB + CREMA-D for more data and better
  generalization across speakers/languages.
- Use `--kfold 5` (or 10) plus averaging predictions across fold models
  (ensembling) for a stronger final model.
