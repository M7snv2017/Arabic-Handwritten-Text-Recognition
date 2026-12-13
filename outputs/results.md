# 📊 Results & Experimental Benchmarks

[← Back to Main Index](../README.md)

This report summarizes all training iterations, the final **Baseline vs. CLAHE** test comparison on **2,306 unseen Arabic lines**, qualitative predictions, and the structure of all saved JSON logs in `outputs/`.

---

## 1. Final Test Benchmark: Baseline vs. CLAHE

Evaluated on the held-out **test split** (122 unseen pages, **2,306 clean Arabic lines**) using [`outputs/comparative_benchmark.json`](./comparative_benchmark.json):

| Metric | Baseline (Grayscale) | Enhanced (CLAHE) | Winner |
| :--- | :---: | :---: | :---: |
| **Test CER (↓)** | 14.93% | **14.72%** | **CLAHE (−0.21 pts)** |
| **Test WER (↓)** | 49.42% | **48.54%** | **CLAHE (−0.88 pts)** |
| **Exact Match Accuracy (↑)** | 7.98% | **8.33%** | **CLAHE (+0.35 pts)** |
| **Test CTC Loss (↓)** | 0.6352 | **0.6346** | **CLAHE** |
| **Best Val CER (↓)** | 14.06% *(Epoch 17)* | **13.83%** *(Epoch 20)* | **CLAHE (−0.23 pts)** |
| **Total Training Time** | **55.0 min** *(25 ep, ES)* | 65.6 min *(28 ep, ES)* | Baseline (10 min faster) |
| **Inference Speed** | 37.82 ms/img | **25.24 ms/img** | **CLAHE (~40 lines/sec)** |

**Conclusion:** **CLAHE** outperforms Baseline on every single validation and test accuracy metric enhancing faint historical ink strokes while maintaining real-time inference speed.

---

## 2. Training Progression Across Iterations (Why Accuracy Jumped 5×)

![All Metrics Overview Across Trainings](./plots/00_all_metrics_overview.png)

| Training | Run Directories | Key Setup / Changes | Best Val CER | Best Val WER | Best Val Acc | Time/Epoch | Key Takeaway |
| :---: | :--- | :--- | :---: | :---: | :---: | :-: | :--- |
| **1** | `20261021_234550` (Base)<br/>`20261022_010450` (CLAHE) | 3-Layer CNN, `H=32`, `V=163`, 6.4K lines *(partial data)*, **No RTL** | 68.71%<br/>69.33% | 106.12%<br/>104.69% | 1.07%<br/>0.59% | 84s<br/>86s | Linux `*.jpg` bug lost 62% of pages; no RTL flip trapped CTC |
| **2** | `20261026_174042` (Base)<br/>`20261026_214302` (CLAHE) | Fixed `.jpg` bug → 19.3K lines, 3-Layer CNN, `H=32`, `V=177`, **No RTL** | 74.64%<br/>73.14% | 103.66%<br/>102.06% | 0.08%<br/>0.32% | 288s<br/>307s | 3× more data still stuck at ~73% Test CER without RTL |
| **3** | `20261027_084508` (Base)<br/>`20261027_131221` (CLAHE) | **7-Layer VGG CNN, `H=64`, Clean `V=69`**, `B=20`, **still No RTL** | 68.21%<br/>72.03% | 100.45%<br/>100.87% | 0.37%<br/>0.00% | 319s<br/>351s | **Diagnostic proof:** even 8.66M VGG stuck at ~68% without RTL! |
| **4 (Final)** | **`20261027_161207` (Base)**<br/>**`20261027_170823` (CLAHE)** | **Added RTL Flip + `has_arabic` + AMP FP16 + `BucketBatchSampler` + Early Stop** | **14.06%**<br/>**13.83%** | **47.40%**<br/>**46.29%** | **6.89%**<br/>**8.32%** | **132s**<br/>**141s** | **~58-pt CER drop** and **2.4× faster epochs**! |

---

## 3. Detailed Metric Plots

<details open>
<summary><b>Click to toggle individual metric comparison plots (CER, WER, Exact Match, Loss)</b></summary>

![CER Comparison](./plots/01_cer_comparison.png)
![WER Comparison](./plots/02_wer_comparison.png)
![Exact Match Accuracy Comparison](./plots/03_acc_comparison.png)
![CTC Loss Comparison](./plots/04_loss_comparison.png)

</details>

---

## 4. Qualitative Test Samples & Live Custom Inference

### Sample Test Set Predictions (From [`comparative_benchmark.json`](./comparative_benchmark.json))

| Line | Ground Truth (Normalized Arabic) | Baseline Prediction | CLAHE Prediction |
| :-: | :--- | :--- | :--- |
| **1** | `حتي تعرف كيف تداويه.. والراي عندي ان تعملي كل الوسائط حتي` | `حتي تعرف كيف تداويه .. والراي عندي ان تعملي كل الوسائط حتي` *(1.8% CER)* | `حتي تعرف كيف تداويه.. والراي عندي ان تعملي كل الوسائط حتي` ***(0.0% CER Exact Match!)*** |
| **2** | `الي بيروت واشاهد اهلي واقاربي` | `الي بدوت واتا حداهلي واقاربي` *(20.7% CER)* | `الي بيروت واشاهد اهلي واقاربي` ***(0.0% CER Exact Match!)*** |
| **3** | `ان يحضر ان يفحص البول والدم من السكر ويجلب معه نتيجه الفحص` | `ان يحضر ان يخص البول والدم من السكر ويجلب معه "نتجه الفحرص` *(8.6% CER)* | `ان يحضر ان يفخص البول والدم من السكر ويجلب معه "نتيجه الفحص` *(3.5% CER)* |
| **4** | `عنها ثلاث جنيهات ...` | `عنها ثلاث جنيهات ...` ***(0.0% CER)*** | `عنها ثلاث جنيهات ...` ***(0.0% CER)*** |

### Early Run vs. Live Final Inference Screenshots

<details>
<summary><b>Training 1 & 2 Terminal Screenshots (Before RTL Fix ~73% CER)</b></summary>

![Run 1 Setup](./screenshots/run1_baseline_setup.jpg)
![Run 2 Evaluation Before RTL Fix](./screenshots/run2_eval_comparison.jpg)

</details>

**Live Custom Out-of-Dataset Inference (`salam.png` → Final Model):**

![Custom Input Line](./screenshots/salam_input.png)
![Final Model Live Inference](./screenshots/predict_salam_output.png)

---

## 5. `outputs/` Directory Structure & JSON Schemas

```text
outputs/
├── results.md                        # This document
├── comparative_benchmark.json        # Side-by-side Final Baseline & CLAHE test results + 30 samples each
├── evaluation_normal.json            # Final Baseline test summary + 30 qualitative samples
├── evaluation_clahe.json             # Final CLAHE test summary + 30 qualitative samples
├── evaluation_results.json           # Legacy Run 1 CLAHE test benchmark (902 samples, 69.65% CER)
├── plots/
│   ├── 00_all_metrics_overview.png   # 2×2 dashboard of CER, WER, Exact Match, and Loss
│   ├── 01_cer_comparison.png         # Validation CER bar chart across Trainings 1–4
│   ├── 02_wer_comparison.png         # Validation WER bar chart across Trainings 1–4
│   ├── 03_acc_comparison.png         # Validation Exact Match chart across Trainings 1–4
│   └── 04_loss_comparison.png        # Validation CTC Loss chart across Trainings 1–4
├── screenshots/                      # Terminal setup, evaluation, and predict.py screenshots
└── runs/
    ├── run_20261021_234550_baseline/ # Training 1 Baseline (config.json, vocab.json, training_log.json)
    ├── run_20261022_010450_clahe/    # Training 1 CLAHE
    ├── run_20261026_174042_baseline/ # Training 2 Baseline
    ├── run_20261026_214302_clahe/    # Training 2 CLAHE
    ├── run_20261027_084508_baseline/ # Training 3 Baseline (7-Layer VGG, No RTL)
    ├── run_20261027_131221_clahe/    # Training 3 CLAHE
    ├── run_20261027_161207_baseline/ # Training 4 Final Baseline (Best Val CER: 14.06%)
    └── run_20261027_170823_clahe/    # Training 4 Final CLAHE (Best Val CER: 13.83%)
```

### `training_log.json` Schema (per run)
```json
{
  "config": { "pipeline_mode": "clahe", "img_height": 64, "rtl_flip": true, "amp": true },
  "best_summary": {
    "best_cer": { "epoch": 20, "cer": 0.1383, "wer": 0.4629, "acc": 0.0832, "loss": 0.6728 }
  },
  "history": [
    {
      "epoch": 20,
      "duration_seconds": 142.0,
      "learning_rate": 0.0005,
      "train": { "loss": 0.2239, "cer_percent": 6.6, "wer_percent": 22.8, "exact_match_percent": 31.1 },
      "val":   { "loss": 0.6728, "cer_percent": 13.83, "wer_percent": 46.29, "exact_match_percent": 8.32 },
      "ratios": { "val_to_train_loss_ratio": 3.0, "val_to_train_cer_ratio": 2.1 }
    }
  ]
}
```

### `comparative_benchmark.json` Schema
```json
{
  "Baseline (Without CLAHE)": {
    "metrics": { "loss": 0.6352, "cer_percent": 14.93, "wer_percent": 49.42, "exact_match_percent": 7.98, "total_samples": 2306 },
    "samples": [{ "image": "dataset/images/...", "ground_truth": "...", "predicted": "...", "cer": 0.0862, "wer": 0.25, "exact_match": false }]
  },
  "Enhanced (With CLAHE)": {
    "metrics": { "loss": 0.6346, "cer_percent": 14.72, "wer_percent": 48.54, "exact_match_percent": 8.33, "total_samples": 2306 },
    "samples": [ "..." ]
  }
}
```

