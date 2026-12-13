# 🧠 Model Architecture (CRNN-CTC)

[← Back to Main Index](../README.md)

The recognition engine is a **Convolutional Recurrent Neural Network (CRNN)** trained end-to-end with **Connectionist Temporal Classification (CTC)** loss ([`scripts/model.py`](../scripts/model.py)). It transcribes variable-width Arabic handwritten lines **without** explicit character segmentation.

---

## 1. Pipeline Overview

Two identical CRNN architectures are trained and compared differing only by the inclusion of **CLAHE** contrast enhancement before the CNN:

![Baseline vs Enhanced Pipeline](./Baseline-vs-Enhanced-Pipeline-Overview.jpg)

![CRNN-CTC End-to-End Architecture](./CRNN-CTC-Architecture.jpg)

---

## 2. Layer-by-Layer Architecture (`8,662,277` Parameters)

Input tensor shape: **`(B, 1, 64, W)`** — grayscale, fixed height `64 px`, variable width `W`, mirrored horizontally for **Right-to-Left (RTL)** alignment.

| Stage | Layers | Output Shape `(B, ...)` | Receptive Field | Trainable Params |
| :--- | :--- | :--- | :-: | --: |
| **CNN Stage 1** | `Conv2d(1→64, 3×3)` + `BN` + `ReLU` → `Conv2d(64→64, 3×3)` + `BN` + `ReLU` → `MaxPool(2×2)` | `(B, 64, 32, W/2)` | `6 × 6` | 37,824 |
| **CNN Stage 2** | `Conv2d(64→128, 3×3)` + `BN` + `ReLU` → `Conv2d(128→128, 3×3)` + `BN` + `ReLU` → `MaxPool(2×2)` | `(B, 128, 16, W/4)` | `16 × 16` | 221,952 |
| **CNN Stage 3** | `Conv2d(128→256, 3×3)` + `BN` + `ReLU` → `Conv2d(256→256, 3×3)` + `BN` + `ReLU` → **`MaxPool(2×1)`** | `(B, 256, 8, W/4)` | `36 × 32` | 886,272 |
| **CNN Stage 4** | `Conv2d(256→512, 3×3)` + `BN` + `ReLU` → **`MaxPool(2×1)`** | `(B, 512, 4, W/4)` | **`60 × 40`** | 1,181,184 |
| **Map-to-Sequence** | `view(B, 2048, T)` → `permute(0, 2, 1)` where `T = W // 4` | `(B, T, 2048)` | — | 0 |
| **BiLSTM Layer 1** | Bidirectional LSTM (`2048 → 256` fwd + `256` bwd) + `Dropout(0.2)` | `(B, T, 512)` | Global | 4,722,688 |
| **BiLSTM Layer 2** | Bidirectional LSTM (`512 → 256` fwd + `256` bwd) | `(B, T, 512)` | Global | 1,576,960 |
| **Linear Head** | `Linear(512 → 69)` character logits (index `0` = CTC `<blank>`) | `(B, T, 69)` | Global | 35,397 |
| **Total** | **7 Conv + 2 BiLSTM + 1 Linear** *(~33.04 MB in FP32)* | `(B, T, 69)` | **Global** | **8,662,277** |

---

## 3. Why These Design Choices?

- **7-Layer VGG CNN + `H = 64`:** Upgraded from an initial 3-layer CNN (`H = 32`, `4.66M` params, `22×18` receptive field). Doubling height preserves tiny 1-, 2-, and 3-dot Arabic *i'jam* distinctions (`ب / ت / ث / ن / ي`), while 7 conv layers expand the receptive field to **`60×40 px`** (covering ~94% of line height).
- **Asymmetric `MaxPool(2×1)` in Stages 3 & 4:** Collapses vertical height (`16 → 8 → 4`) while **freezing horizontal width at `W/4`**, keeping enough horizontal time steps (`T`) for dense cursive Arabic letters and CTC alignment.
- **Preserving 4 Vertical Bands (`512 × 4 = 2048`):** Keeps vertical spatial awareness (top dots/ascenders vs. baseline strokes vs. bottom dots/descenders) entering the sequence reader.
- **Right-to-Left (RTL) Horizontal Flip:** Arabic reads right-to-left, while CNN columns scan left-to-right and CTC is strictly monotonic. Mirroring the input image (`cv2.flip(img, 1)`) aligns image time slices with Unicode label order—our single biggest accuracy breakthrough.
- **2-Layer Bidirectional LSTM:** Reads every line in both directions so each character prediction uses both preceding and following cursive context. Inside each LSTM cell, **Forget, Input, Candidate, and Output gates** maintain long-range line memory without vanishing gradients.
- **CTC Loss & Greedy Decoding:** Aligns `T` visual slices to variable-length target text without character bounding boxes. At inference, greedy decoding picks `argmax` per slice, collapses consecutive duplicates, and removes `<blank>` tokens (`idx = 0`).

---

## 4. Architecture Files & Paths

```text
plan/
├── architecture.md                              # This document
├── metrics_and_parameters.md                    # Hyperparameters & evaluation metrics
├── architecture.txt                             # ASCII pipeline overview
├── Baseline-vs-Enhanced-Pipeline-Overview.jpg   # Two-track pipeline diagram
└── CRNN-CTC-Architecture.jpg                    # Full CRNN-CTC block diagram

scripts/
└── model.py                                     # CRNN PyTorch module (forward, decode_greedy, summary)
```

