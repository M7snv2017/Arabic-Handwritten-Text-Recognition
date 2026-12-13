# 🛠️ Setup & Usage Guide

[← Back to Main Index](README.md)

This guide covers how to set up the containerized GPU environment, prepare the dataset, train both pipelines, evaluate models, and run single-image Arabic inference.

---

## 1. Environment & Requirements

- **Hardware Tested:** NVIDIA GeForce RTX 4070 (12 GB VRAM) with CUDA 11.8
- **Container Base:** `pytorch/pytorch:2.1.2-cuda11.8-cudnn8-runtime` ([Dockerfile](Dockerfile))
- **Shared Memory:** `shm_size: "4gb"` in [docker-compose.yml](docker-compose.yml) *(required for 6-worker PyTorch DataLoaders)*
- **Python Packages** ([requirements.txt](requirements.txt)): `torch>=2.0.0`, `numpy<2`, `opencv-python-headless>=4.5.0`, `matplotlib>=3.5.0`, `rapidfuzz>=2.0.0`, `Pillow>=9.0.0`

---

## 2. Quick Start (Docker + GPU)

```powershell
# 1. Build and start the GPU container in detached mode
docker-compose up -d --build

# 2. Verify CUDA GPU is visible inside the container
docker-compose exec htr_service python -c "import torch; print(torch.cuda.get_device_name(0))"
```

*(Alternative without Docker: create a Python 3.10+ environment with PyTorch CUDA and run `pip install -r requirements.txt`.)*

---

## 3. Running the Pipeline Step by Step

### Step 1 Prepare the Muharaf Dataset
Place the raw Muharaf `.jpg`/`.xml` manuscript files inside `dataset/data/`, then run:
```powershell
docker-compose exec htr_service python scripts/data_preparing.py
```
Generates `dataset/images/*.png`, `dataset/labels/*.txt`, and `dataset/annotations.json`.

### Step 2   Train Baseline & Enhanced (CLAHE) Models
```powershell
# Baseline (Grayscale)
docker-compose exec htr_service python scripts/train.py --epochs 50

# Enhanced (CLAHE)
docker-compose exec htr_service python scripts/train.py --use-clahe --epochs 50
```
Every run saves its own timestamped folder under `outputs/runs/run_<YYYYMMDD_HHMMSS>_<mode>/` containing `config.json`, `vocab.json`, `training_log.json`, and model checkpoints (`best_model_cer.pt`, `best_model_loss.pt`, `best_model_acc.pt`, `last_model.pt`), plus copies the best checkpoint to `dataset/best_normal.pt` or `dataset/best_clahe.pt`.

### Step 3   Evaluate & Compare on Test Split
```powershell
docker-compose exec htr_service python scripts/evaluate.py --compare --split test --output-json outputs/comparative_benchmark.json
```
Produces `outputs/comparative_benchmark.json`, `outputs/evaluation_normal.json`, and `outputs/evaluation_clahe.json` in a single pass.

### One-Command Full Automation (`run_all.ps1`)
Run Steps 2 and 3 automatically with per-step timing:
```powershell
.\run_all.ps1
```

---

## 4. Single-Image Inference (`scripts/predict.py`)

Transcribe any handwritten Arabic line image (`.png`, `.jpg`, `.jpeg`) including transparent PNGs or images with large blank margins (auto-cropped automatically):

```powershell
python scripts/predict.py --image path/to/line.png --checkpoint dataset/best_clahe.pt
```

### Live Out-of-Dataset Example (`salam.png`)
**Input handwritten line:**

![Custom Handwritten Input](outputs/screenshots/salam_input.png)

**CLI prediction output:**

![CLI Inference Output](outputs/screenshots/predict_salam_output.png)

*(Note: Windows PowerShell displays unshaped Arabic glyphs left-to-right; the decoded Unicode string is `السلام عليكم ورحمه الله وبركاته`.)*

---

## 5. Setup & Script File Paths

| Path | Purpose |
| :--- | :--- |
| `Dockerfile` | Installs OpenCV system libs (`libgl1`, `libglib2.0-0`) and Python requirements on PyTorch 2.1.2 + CUDA 11.8 |
| `docker-compose.yml` | Configures NVIDIA GPU passthrough, `shm_size: "4gb"`, and live mounts for `./dataset`, `./outputs`, `./scripts` |
| `requirements.txt` | Core Python package versions |
| `run_all.ps1` | PowerShell orchestrator for Baseline training → CLAHE training → `--compare` test evaluation |
| `scripts/train.py` | Full training loop with AMP FP16, `BucketBatchSampler`, early stopping, and JSON artifact logging |
| `scripts/evaluate.py` | Evaluates single checkpoints or compares Baseline vs. CLAHE side-by-side |
| `scripts/predict.py` | Standalone inference script reading `img_height`, `hidden_size`, `use_clahe`, and `rtl_flip` from checkpoint `config` |

