# Arabic Handwritten Text Recognition (HTR) - Project Checkpoint

## 1. Project Setup & Environment

* **Docker & CUDA Setup:** Containerized environment using PyTorch 2.1.2 with CUDA 11.8 on an NVIDIA GeForce RTX 4070 (`docker-compose.yml` and `Dockerfile`).
* **Raw Dataset (Muharaf):** 1,216 historical manuscript pages written by multiple scribes in Arabic.
* **Data Preparation Bug Fix:** Fixed Linux case-sensitivity in `scripts/data_preparing.py` (`.jpg` vs `.JPG`), unlocking all 1,216 pages (24,149 total text lines) instead of the initial 457 pages (8,176 lines).
* **Dataset Splits:** 972 pages for training (19,278 lines), 122 pages for validation (2,472 lines), and 122 pages for testing (2,399 lines).

---

## 2. Deep Learning Architecture & Pipeline

### A. Input Layer
* **Shape `(1, 32, W)`:** 1 grayscale channel, 32 pixels fixed height, and variable width $W$ scaled to preserve original aspect ratio with white background padding.

### B. Convolutional Neural Network (CNN) Feature Extractor
* **Stage 1 (Conv 64 + MaxPool):** 64 filters scanning low-level pen strokes, downsampling height to 16 and width to $W/2$.
* **Stage 2 (Conv 128 + MaxPool):** 128 filters extracting curves and letter contours, downsampling height to 8 and width to $W/4$.
* **Stage 3 (Conv 256 + Asymmetric MaxPool):** 256 filters detecting cursive sub-words, downsampling height to 4 while preserving horizontal resolution at $W/4$.
* **CNN Output Feature Map `(256, 4, W/4)`:** 256 feature channels across 4 vertical slices and $W/4$ horizontal time steps.

### C. Sequence Modeling (BiLSTM)
* **Feature Reshaping:** Flattens channels and height into $256 \times 4 = 1024$ features per horizontal slice.
* **2-Layer Bidirectional LSTM:** Layer 1 learns letter-to-letter transitions; Layer 2 learns contextual word structures.
* **Bidirectional Reading:** Scans forward (left-to-right) and backward (right-to-left) to capture Arabic cursive dependencies.
* **Output `(W/4, 512)`:** 512 contextual feature numbers representing each vertical time slice.

### D. Classification & CTC Alignment
* **Linear Classifier:** Projects each 512-dimension slice into character logits matching the vocabulary size plus the blank token.
* **CTC Loss (Connectionist Temporal Classification):** Aligns time slices to target text without requiring character-level bounding boxes.
* **CTC Greedy Decoding:** Picks the highest-probability character per time slice, collapses consecutive identical characters, and removes blanks.

### E. Optimization & Training Controls
* **Adam Optimizer:** Adaptive moment estimation with learning rate $0.001$ and weight decay $5\times10^{-5}$.
* **ReduceLROnPlateau Scheduler:** Cuts the learning rate by $50\%$ when validation loss plateaus for 3 epochs.
* **CLAHE Pipeline:** Contrast Limited Adaptive Histogram Equalization enhancing faint ink strokes against aged paper background.

### F. Evaluation Metrics
* **Character Error Rate (CER):** Levenshtein edit distance at the character level: $(S + D + I) / N$.
* **Word Error Rate (WER):** Levenshtein edit distance at the whitespace-separated word level.
* **Exact Match Accuracy:** Strict binary accuracy requiring the entire line of text to match 100%.

---

## 3. Scripts Overview

* `scripts/data_preparing.py`: Parses PageXML files, applies polygon masks to crop text lines, and generates train/val/test splits in `dataset/annotations.json`.
* `scripts/image_Preprocessing.py`: Implements `MuharafDataset` (aspect-ratio resizing, normalization, CLAHE) and `htr_collate_fn` (variable-width batch padding).
* `scripts/vocab.py`: Extracts unique characters, builds character-to-index mappings, and executes CTC greedy decoding.
* `scripts/model.py`: Defines the PyTorch CRNN architecture (CNN visual backbone, 2-layer BiLSTM, Linear projection, and decoding methods).
* `scripts/train.py`: Full training loop with live progress bars, checkpoint saving (`best_model_cer.pt`, `best_model_loss.pt`, `last_model.pt`), and metric logging to `training_log.json`.
* `scripts/evaluate.py`: Evaluation engine supporting single-checkpoint testing and `--compare` side-by-side benchmarking.
* `run_all.ps1`: Automated PowerShell orchestrator running Baseline training, Baseline testing, CLAHE training, and final comparative evaluation.

---

## 4. Experimental Results Checkpoint

### Run 1: Initial Subset (8,176 Lines)
* Baseline Test: CER 68.97%, WER 107.15%, Exact Match 0.22%
* CLAHE Test: CER 69.65%, WER 106.03%, Exact Match 0.22%

### Run 2: Full Dataset (24,149 Lines, 177 Vocab Classes)
* Baseline Test: CER 73.63%, WER 103.08%, Exact Match 0.13%
* CLAHE Test: CER 73.26%, WER 101.08%, Exact Match 0.38%
* **Outcome:** CLAHE outperformed Baseline across all metrics on the full dataset (lower CER, lower WER, and higher exact match).

---

## 5. Next Planned Milestones

1. **Vocabulary Cleaning:** Strip noisy Latin characters, control characters, and unneeded symbols, normalizing Arabic characters to reduce vocabulary from 177 to ~68 classes.
2. **7-Layer VGG CNN:** Replace the shallow 3-layer CNN with a 7-layer deep feature extractor.
3. **Image Height Upgrade:** Increase image height from 32 to 64 pixels to resolve Arabic dots and diacritics.
4. **Batch Size Tuning:** Adjust batch size to 20 for optimal memory balance on the RTX 4070.
