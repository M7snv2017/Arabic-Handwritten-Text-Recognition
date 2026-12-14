# Arabic Handwritten Text Recognition (HTR)

An end-to-end, segmentation-free **Deep Learning** pipeline for transcribing historical cursive Arabic manuscripts from the **Muharaf** dataset using a **7-Layer VGG CRNN (CNN + 2-Layer BiLSTM + CTC)**.  
The project systematically compares **Baseline (Grayscale)** against **Enhanced (CLAHE contrast enhancement)** preprocessing across 23,178 cleaned Arabic text lines.

---
<a href="https://colab.research.google.com/drive/1YVlNcG3BABG4AgG9xACOZlgCVRXmBk83?usp=sharing"><h3>Try it in google colab</h3></a>
---
## Tech Stack

### Languages, Deep Learning & Computer Vision
<p align="left">
  <a href="https://www.python.org" target="_blank" rel="noreferrer">
    <img src="https://raw.githubusercontent.com/devicons/devicon/master/icons/python/python-original.svg" alt="Python" width="40" height="40"/>
  </a>
  <a href="https://pytorch.org" target="_blank" rel="noreferrer">
    <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/pytorch/pytorch-original.svg" alt="PyTorch" width="40" height="40"/>
  </a>
  <a href="https://opencv.org" target="_blank" rel="noreferrer">
    <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/opencv/opencv-original.svg" alt="OpenCV" width="40" height="40"/>
  </a>
  <a href="https://numpy.org" target="_blank" rel="noreferrer">
    <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/numpy/numpy-original.svg" alt="NumPy" width="40" height="40"/>
  </a>
  <a href="https://matplotlib.org" target="_blank" rel="noreferrer">
    <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/matplotlib/matplotlib-original.svg" alt="Matplotlib" width="40" height="40"/>
  </a>
</p>

### Infrastructure & Developer Tools
<p align="left">
  <a href="https://www.docker.com" target="_blank" rel="noreferrer">
    <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/docker/docker-original.svg" alt="Docker" width="40" height="40"/>
  </a>
  <a href="https://developer.nvidia.com/cuda-toolkit" target="_blank" rel="noreferrer">
    <img src="https://img.shields.io/badge/CUDA-11.8-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA 11.8" height="36"/>
  </a>
  <a href="https://git-scm.com" target="_blank" rel="noreferrer">
    <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/git/git-original.svg" alt="Git" width="40" height="40"/>
  </a>
  <a href="https://learn.microsoft.com/en-us/powershell/" target="_blank" rel="noreferrer">
    <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/powershell/powershell-original.svg" alt="PowerShell" width="40" height="40"/>
  </a>
</p>

---

## Documentation Index

| # | Section | Link | What's Inside |
| :-: | :--- | :--- | :--- |
| **1** | **Setup & Usage** | [setup.md](setup.md) | Docker + CUDA setup, local/Colab usage, CLI commands, live inference demo, and script paths |
| **2** | **Model Architecture** | [plan/architecture.md](plan/architecture.md) | 7-Layer VGG CNN + 2-Layer BiLSTM + CTC diagrams, tensor shapes, parameter counts, and RTL alignment |
| **3** | **Metrics & Parameters** | [plan/metrics_and_parameters.md](plan/metrics_and_parameters.md) | Hyperparameters, Adam/AMP/CTC training controls, CER/WER/Exact Match formulas, and `config.json` schema |
| **4** | **Dataset & Preprocessing** | [dataset/dataset.md](dataset/dataset.md) | Muharaf PAGE-XML extraction, 69-class Arabic normalization, CLAHE preview, splits, and JSON schemas |
| **5** | **Results & Benchmarks** | [outputs/results.md](outputs/results.md) | Training 1–4 progression plots, Baseline vs. CLAHE test scores, qualitative samples, and `outputs/` JSONs |

---

## Final Results Snapshot (Test Split 2,306 Lines)

| Pipeline | Test CER (↓) | Test WER (↓) | Exact Match (↑) | Latency | Best Val CER |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Grayscale)** | 14.93% | 49.42% | 7.98% | 37.82 ms/img | 14.06% *(Ep 17)* |
| **Enhanced (CLAHE)** | **14.72%** | **48.54%** | **8.33%** | **25.24 ms/img** | **13.83%** *(Ep 20)* |

![Training Progress Overview](outputs/plots/00_all_metrics_overview.png)

> Fixing **Right-to-Left (RTL) horizontal mirroring** alongside the 7-layer VGG CNN (`H=64`) and 69-class clean Arabic vocabulary dropped Test CER from **73.26% → 14.72%** (~80% relative error reduction). See full analysis in [outputs/results.md](outputs/results.md).

---

## Repository Structure

```text
Human-Text-Recognition/
├── README.md                          # Main project index & overview (this file)
├── setup.md                           # Environment, Docker/CUDA & execution guide
├── Dockerfile                         # PyTorch 2.1.2 + CUDA 11.8 runtime image
├── docker-compose.yml                 # GPU container config (4 GB shared memory + volume mounts)
├── requirements.txt                   # Python dependencies
├── run_all.ps1                        # Automated Baseline + CLAHE + Test Comparison script
│
├── plan/                              # Architecture docs & pipeline diagrams
│   ├── architecture.md                # Detailed CRNN-CTC architecture & layer specs
│   ├── metrics_and_parameters.md      # Training hyperparameters & evaluation metrics
│   ├── architecture.txt               # Text-based pipeline sketch
│   ├── Baseline-vs-Enhanced-Pipeline-Overview.jpg
│   └── CRNN-CTC-Architecture.jpg
│
├── dataset/                           # Dataset docs, sample pages & generated annotations
│   ├── dataset.md                     # Muharaf dataset, preprocessing & JSON schemas
│   ├── example_annotations.json       # Sample structure of annotations.json
│   ├── middle_milestone_preview.png   # Raw vs. Grayscale vs. CLAHE visual preview
│   └── data/                          # Sample raw Muharaf pages (.jpg, .xml, .json)
│
├── scripts/                           # Modular Python pipeline
│   ├── data_preparing.py              # PAGE-XML parser, polygon line cropper & 80/10/10 splitter
│   ├── vocab.py                       # Arabic text normalization & 69-class CTC tokenizer
│   ├── image_Preprocessing.py         # CLAHE, RTL flip, H=64 dataset loader & BucketBatchSampler
│   ├── model.py                       # 7-Layer VGG CNN + 2-Layer BiLSTM + Linear CRNN (8.66M params)
│   ├── metrics.py                     # Fast Levenshtein CER, WER & Exact Match (rapidfuzz)
│   ├── train.py                       # AMP FP16 training loop, early stopping & JSON logger
│   ├── evaluate.py                    # Single-model & --compare test benchmark engine
│   ├── predict.py                     # Standalone CLI inference with auto-cropping
│   ├── final_milestone.py             # Dataset stats & preprocessing visualization script
│   └── plot_training_comparison.py    # Generates comparison plots in outputs/plots/
│
└── outputs/                           # Saved logs, plots, screenshots & benchmarks
    ├── results.md                     # Full results report & experiment evolution
    ├── comparative_benchmark.json     # Final Baseline vs. CLAHE test evaluation report
    ├── evaluation_normal.json         # Final Baseline test report
    ├── evaluation_clahe.json          # Final CLAHE test report
    ├── plots/                         # High-res metric comparison charts (00–04)
    ├── screenshots/                   # Terminal run logs & live inference screenshots
    └── runs/                          # Per-run config.json, vocab.json & training_log.json
```
