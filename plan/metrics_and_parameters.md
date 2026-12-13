# ⚙️ Metrics & Hyperparameters

[← Back to Main Index](../README.md)

This page documents the exact training configuration, optimization controls, evaluation metrics, and `config.json` structure used in the final upgraded runs ([`scripts/train.py`](../scripts/train.py), [`scripts/metrics.py`](../scripts/metrics.py)).

---

## 1. Training Hyperparameters & Controls

| Parameter | Final Value | Previous Value *(Runs 1–2)* | Why Chosen |
| :--- | :---: | :---: | :--- |
| **Input Height (`--img-height`)** | `64 px` | `32 px` | 4× pixel area preserves small Arabic dots and loops |
| **Batch Size (`--batch-size`)** | `20` | `32` | Fits `H=64` + 7-layer CNN comfortably in 12 GB RTX 4070 VRAM |
| **Batch Sampling** | `BucketBatchSampler` | Random shuffle | Groups similar-width lines (`chunk_batches=50`), cutting padding waste by ~25% |
| **RTL Mirroring** | `True` (`cv2.flip`) | `False` | Aligns CNN left-to-right scan with Arabic right-to-left reading order |
| **Loss Function** | `CTCLoss(blank=0, zero_infinity=True)` | Same | Segmentation-free alignment; `zero_infinity=True` guards against `NaN` |
| **Optimizer** | `Adam` | `Adam` | Per-parameter adaptive step sizes across CNN, BatchNorm, and BiLSTM |
| **Initial Learning Rate (`--lr`)** | `0.001` | `0.001` | Fast escape from initial CTC blank-collapse plateau (by Epoch 2) |
| **Weight Decay (`--weight-decay`)** | `1e-5` | `1e-5` / `5e-5` | Gentle L2 weight regularization |
| **LR Scheduler** | `ReduceLROnPlateau` (`factor=0.5`, `patience=3`) | Same | Halves LR when validation CTC loss plateaus (drives sharpest CER drop) |
| **Gradient Clipping** | `max_norm = 5.0` | Same | Prevents exploding gradients during BiLSTM Backpropagation Through Time |
| **Mixed Precision (AMP)** | **FP16** forward + **FP32** CTC loss | FP32 only | ~1.5×–2× faster on Tensor Cores while keeping CTC `log_softmax` numerically stable |
| **Max Epochs & Early Stopping** | `50` epochs, `--patience 8` | `50` *(no early stop)* | Stops automatically after 8 epochs without Val CER improvement (stopped at Ep 25 / 28) |
| **DataLoader Workers** | `6` *(persistent + pinned memory)* | `2` | Keeps GPU fed with `shm_size: "4gb"` in Docker |
| **Random Seed (`--seed`)** | `42` | `42` | Reproducible splits, sampling, and weight initialization |

---

## 2. Evaluation Metrics ([`scripts/metrics.py`](../scripts/metrics.py))

All edit distances are computed with **Levenshtein distance** via the C++-accelerated `rapidfuzz` library (with a pure-Python fallback) and micro-averaged across the entire split in `MetricTracker`:

| Metric | Formula | What It Measures |
| :--- | :--- | :--- |
| **Character Error Rate (CER ↓)** | $\frac{\sum (S_c + D_c + I_c)}{\sum N_{\text{chars}}}$ | Primary HTR metric — fraction of character substitutions, deletions, or insertions |
| **Word Error Rate (WER ↓)** | $\frac{\sum (S_w + D_w + I_w)}{\sum N_{\text{words}}}$ | Strict word-level edit distance (even 1 missed dot or space marks a whole word wrong) |
| **Exact Match Accuracy (↑)** | $\frac{1}{N}\sum \mathbf{1}[\hat{Y}_i = Y_i]$ | Percentage of full ~50-character lines transcribed 100% identically |
| **CTC Loss (↓)** | $-\frac{1}{B}\sum \frac{1}{\|Y_b\|}\log P(Y_b \mid X_b)$ | Alignment negative log-likelihood used for training and LR scheduling |

![CTC Loss Comparison Across Trainings](../outputs/plots/04_loss_comparison.png)

---

## 3. Run Configuration Path & JSON Schema

Every training run automatically saves its exact hyperparameters to:
`outputs/runs/run_<YYYYMMDD_HHMMSS>_<baseline|clahe>/config.json`

Example from [`outputs/runs/run_20261027_170823_clahe/config.json`](../outputs/runs/run_20261027_170823_clahe/config.json):
```json
{
  "timestamp": "20261027_170823",
  "run_dir": "outputs/runs/run_20261027_170823_clahe",
  "pipeline_mode": "clahe",
  "use_clahe": true,
  "epochs": 50,
  "batch_size": 20,
  "lr": 0.001,
  "weight_decay": 1e-05,
  "vocab_size": 69,
  "img_height": 64,
  "hidden_size": 256,
  "train_samples": 18493,
  "val_samples": 2379,
  "rtl_flip": true,
  "amp": true,
  "patience": 8,
  "device": "cuda"
}
```

### Related Files
- [`scripts/train.py`](../scripts/train.py) — CLI arguments, optimizer, AMP `GradScaler`, scheduler, and early stopping
- [`scripts/metrics.py`](../scripts/metrics.py) — `edit_distance`, `compute_cer`, `compute_wer`, `compute_exact_match`, `MetricTracker`
- [`outputs/runs/`](../outputs/runs/) — Saved `config.json` and `training_log.json` for every experiment

