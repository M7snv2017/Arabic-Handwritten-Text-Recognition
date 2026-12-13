import os
import sys
import argparse
import warnings
import cv2
import json
import torch
import numpy as np

# Suppress PyTorch 2.6 weights_only warning for clean output
warnings.filterwarnings("ignore", category=FutureWarning)

# Ensure UTF-8 printing in Windows console for Arabic characters
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from model import CRNN
from vocab import CharVocab
from image_Preprocessing import apply_clahe

def auto_crop_text(img: np.ndarray, margin: int = 12) -> np.ndarray:
    """
    Automatically detects the text bounding box and trims excessive blank margins.
    HTR models expect line-level images where text occupies the vertical height.
    """
    if img is None or img.size == 0:
        return img

    h, w = img.shape
    # Estimate background intensity from corners
    corners = [img[0:15, 0:15], img[0:15, -15:], img[-15:, 0:15], img[-15:, -15:]]
    bg_val = float(np.median([np.median(c) for c in corners]))

    # Text is typically darker than background on manuscripts
    if bg_val > 127:
        # Dark text on light background
        mask = img < (bg_val - 25)
    else:
        # Light text on dark background -> invert first
        img = 255 - img
        bg_val = 255 - bg_val
        mask = img < (bg_val - 25)

    y_idx, x_idx = np.where(mask)
    if len(y_idx) < 50:
        # Not enough foreground pixels detected, return original
        return img

    y1 = max(0, int(np.min(y_idx)) - margin)
    y2 = min(h, int(np.max(y_idx)) + margin)
    x1 = max(0, int(np.min(x_idx)) - margin)
    x2 = min(w, int(np.max(x_idx)) + margin)

    # Only crop if there was significant margin (>15% reduction)
    if (y2 - y1) < 0.85 * h or (x2 - x1) < 0.85 * w:
        return img[y1:y2, x1:x2]
    return img

def preprocess_image(
    image_path: str,
    img_height: int = 64,
    use_clahe: bool = True,
    rtl_flip: bool = True,
    auto_crop: bool = True
) -> tuple:
    """
    Loads and preprocesses a single handwritten text line image:
    1. Read in grayscale
    2. Optional auto-crop to remove huge blank canvas borders
    3. Optional CLAHE contrast enhancement
    4. Scale to fixed height while preserving natural aspect ratio
    5. Horizontal flip (RTL reading direction matching CTC)
    6. Normalize to [0.0, 1.0] and convert to tensor (1, 1, H, W)
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")

    # Handle transparent PNG by reading with alpha and compositing onto white
    raw = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if raw is None or raw.size == 0:
        raise ValueError(f"Failed to read image or image is empty: {image_path}")

    if len(raw.shape) == 3 and raw.shape[2] == 4:
        # RGBA: composite over white background
        bgr = raw[:, :, :3]
        alpha = raw[:, :, 3].astype(np.float32) / 255.0
        white_bg = np.ones_like(bgr, dtype=np.float32) * 255.0
        composited = (bgr.astype(np.float32) * alpha[:, :, None] + white_bg * (1.0 - alpha[:, :, None])).astype(np.uint8)
        img = cv2.cvtColor(composited, cv2.COLOR_BGR2GRAY)
    elif len(raw.shape) == 3:
        img = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    else:
        img = raw

    orig_h, orig_w = img.shape

    # 1. Auto-crop whitespace/canvas margins
    if auto_crop:
        img = auto_crop_text(img)
    cropped_h, cropped_w = img.shape

    # 2. Apply CLAHE if enabled
    if use_clahe:
        img = apply_clahe(img)

    # 3. Resize preserving aspect ratio
    h, w = img.shape
    scale = img_height / max(1, h)
    new_w = max(16, int(round(w * scale)))
    img = cv2.resize(img, (new_w, img_height), interpolation=cv2.INTER_AREA)

    # 4. Horizontal flip (RTL alignment)
    if rtl_flip:
        img = cv2.flip(img, 1)

    # 5. Normalize to [0.0, 1.0]
    img_norm = img.astype(np.float32) / 255.0
    tensor = torch.from_numpy(img_norm).unsqueeze(0).unsqueeze(0)  # Shape: (1, 1, H, W)
    
    dims_info = {
        "orig": (orig_w, orig_h),
        "cropped": (cropped_w, cropped_h),
        "input": (new_w, img_height)
    }
    return tensor, dims_info

def predict_single_image(
    image_path: str,
    # checkpoint_path: str = "dataset/best_clahe.pt",
    checkpoint_path: str = "dataset/best_clahe.pt",
    vocab_path: str = None,
    device: str = None,
    auto_crop: bool = True
) -> tuple:
    """Predicts Arabic transcription for a single image."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)

    # 1. Load checkpoint
    if not os.path.exists(checkpoint_path):
        fallback = os.path.join("outputs", os.path.basename(checkpoint_path))
        if os.path.exists(fallback):
            checkpoint_path = fallback
        else:
            raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=dev, weights_only=False)
    config = ckpt.get("config", {})

    img_height = config.get("img_height", 64)
    hidden_size = config.get("hidden_size", 256)
    use_clahe = config.get("use_clahe", "clahe" in checkpoint_path.lower())
    rtl_flip = config.get("rtl_flip", True)

    # 2. Load Vocabulary
    if vocab_path is None:
        candidate = os.path.join(os.path.dirname(checkpoint_path), "vocab.json")
        if os.path.exists(candidate):
            vocab_path = candidate
        elif os.path.exists("dataset/vocab.json"):
            vocab_path = "dataset/vocab.json"
        else:
            raise FileNotFoundError("vocab.json not found. Please provide --vocab-path.")

    vocab = CharVocab.load(vocab_path)

    # 3. Initialize and load model
    model = CRNN(
        vocab_size=len(vocab),
        img_height=img_height,
        hidden_size=hidden_size
    ).to(dev)

    state_dict = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state_dict)
    model.eval()

    # 4. Preprocess Image
    img_tensor, dims = preprocess_image(
        image_path=image_path,
        img_height=img_height,
        use_clahe=use_clahe,
        rtl_flip=rtl_flip,
        auto_crop=auto_crop
    )
    img_tensor = img_tensor.to(dev)

    # 5. Forward Pass and Greedy Decode
    with torch.no_grad():
        logits = model(img_tensor)
        predicted_text = model.decode_greedy(logits, vocab)[0]

    return predicted_text, {
        "dims": dims,
        "checkpoint": checkpoint_path,
        "use_clahe": use_clahe,
        "device": device
    }

def main():
    parser = argparse.ArgumentParser(description="HTR Single Image Inference")
    parser.add_argument("--image", "-i", type=str, required=True, help="Path to input line image (.png, .jpg, .jpeg)")
    parser.add_argument("--checkpoint", "-c", type=str, default="dataset/best_clahe.pt", help="Path to model checkpoint (.pt)")
    parser.add_argument("--vocab-path", "-v", type=str, default=None, help="Optional path to vocab.json")
    parser.add_argument("--device", "-d", type=str, default=None, help="Device ('cuda' or 'cpu')")
    parser.add_argument("--no-crop", action="store_true", help="Disable automatic whitespace/border cropping")
    args = parser.parse_args()

    try:
        text, meta = predict_single_image(
            image_path=args.image,
            checkpoint_path=args.checkpoint,
            vocab_path=args.vocab_path,
            device=args.device,
            auto_crop=not args.no_crop
        )

        d = meta["dims"]
        print("\n" + "=" * 62)
        print("           ARABIC HANDWRITTEN TEXT RECOGNITION          ")
        print("=" * 62)
        print(f" Image:       {args.image}")
        if d["orig"] != d["cropped"]:
            print(f" Canvas:      {d['orig'][0]}x{d['orig'][1]} px (Auto-cropped to text: {d['cropped'][0]}x{d['cropped'][1]} px)")
        else:
            print(f" Dimensions:  {d['orig'][0]}x{d['orig'][1]} px")
        print(f" Model Input: {d['input'][0]}x{d['input'][1]} px")
        print(f" Checkpoint:  {meta['checkpoint']}")
        print(f" CLAHE Mode:  {'Enabled' if meta['use_clahe'] else 'Disabled'}")
        print(f" Device:      {meta['device']}")
        print("-" * 62)
        print(f" PREDICTION:  {text}")
        print("=" * 62 + "\n")

    except Exception as e:
        print(f"\n[Error] {e}\n", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
