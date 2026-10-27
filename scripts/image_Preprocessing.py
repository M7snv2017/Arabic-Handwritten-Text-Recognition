import os
import cv2
import json
import torch
import numpy as np
from typing import List, Dict, Any, Optional
from torch.utils.data import Dataset

def apply_clahe(img: np.ndarray) -> np.ndarray:
    """
    Contrast Limited Adaptive Histogram Equalization (CLAHE).
    Enhances local contrast and stroke visibility in degraded manuscript images.
    """
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img)

def resolve_path(path: str, base_dir: str = ".") -> str:
    """Resolves relative file paths gracefully."""
    if os.path.exists(path):
        return path
    candidate = os.path.join(base_dir, path)
    if os.path.exists(candidate):
        return candidate
    # Check parent directory fallback
    candidate_parent = os.path.join(base_dir, "..", path)
    if os.path.exists(candidate_parent):
        return candidate_parent
    return path

class MuharafDataset(Dataset):
    """
    PyTorch Dataset for the Muharaf Arabic Manuscript Line-Level Dataset.
    Loads cropped text lines, applies baseline grayscale or CLAHE preprocessing,
    resizes to a fixed height of 32 preserving aspect ratio, and normalizes pixel values.
    """
    def __init__(
        self,
        json_path: str,
        split: str = "train",
        use_clahe: bool = False,
        img_height: int = 32,
        vocab = None
    ):
        self.json_path = json_path
        self.split = split
        self.use_clahe = use_clahe
        self.img_height = img_height
        self.vocab = vocab
        self.samples = []
        
        base_dir = os.path.dirname(os.path.abspath(json_path))
        project_root = os.path.abspath(os.path.join(base_dir, ".."))

        # Load annotations JSON
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"Annotations file not found at: {json_path}")
            
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            
        # Parse nested page -> lines structure
        if split in data:
            for page in data[split]:
                for line in page.get("lines", []):
                    # Resolve full image path
                    raw_img_path = line.get("image_path", "")
                    resolved_img_path = resolve_path(raw_img_path, project_root)
                    
                    self.samples.append({
                        "image_path": resolved_img_path,
                        "label_path": line.get("label_path", ""),
                        "text": line.get("text", "").strip()
                    })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        img_path = sample["image_path"]
        text = sample["text"]
        
        # Load image in grayscale
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        
        # Handle missing or corrupted files gracefully
        if img is None or img.size == 0 or img.shape[0] < 2 or img.shape[1] < 2:
            img = np.ones((self.img_height, 100), dtype=np.uint8) * 255
            
        # Apply CLAHE if enabled (Enhanced Pipeline)
        if self.use_clahe:
            img = apply_clahe(img)
            
        # Maintain aspect ratio and scale to fixed height (32px)
        h, w = img.shape
        scale = self.img_height / max(1, h)
        new_w = int(w * scale)
        
        # Ensure minimum width so CNN sequence length >= target text length for CTC
        min_width_for_ctc = max(16, len(text) * 4 + 4)
        new_w = max(new_w, min_width_for_ctc)
        
        img = cv2.resize(img, (new_w, self.img_height), interpolation=cv2.INTER_AREA)
        
        # Normalize pixel values to [0.0, 1.0]
        # In Muharaf, background is white (1.0) and ink is dark (~0.0)
        img_normalized = img.astype(np.float32) / 255.0
        img_tensor = torch.from_numpy(img_normalized).unsqueeze(0) # (1, H, W)
        
        result = {
            "image": img_tensor,
            "text": text,
            "image_path": img_path,
            "width": new_w
        }
        
        # Encode targets if vocabulary is provided
        if self.vocab is not None:
            encoded_targets = self.vocab.encode(text)
            result["targets"] = torch.tensor(encoded_targets, dtype=torch.long)
            result["target_length"] = len(encoded_targets)
            
        return result

def htr_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Custom collate function for variable-width text line batches.
    Pads all images in the batch to the maximum width with background (1.0).
    
    Computes:
    - input_lengths: CNN downsampled sequence length (width // 4)
    - targets: 1D concatenated tensor for PyTorch CTCLoss
    - target_lengths: 1D tensor containing the length of each transcription
    """
    batch_size = len(batch)
    max_w = max(item["image"].shape[2] for item in batch)
    
    # Pad images on the right with 1.0 (white background)
    padded_images = torch.ones((batch_size, 1, 32, max_w), dtype=torch.float32)
    
    input_lengths = []
    texts = []
    paths = []
    
    has_targets = "targets" in batch[0]
    target_list = []
    target_lengths = []
    
    for i, item in enumerate(batch):
        img = item["image"]
        w = img.shape[2]
        padded_images[i, :, :, :w] = img
        
        # CNN width reduction factor is 4 (two 2x2 max-pools)
        cnn_seq_len = max(1, w // 4)
        input_lengths.append(cnn_seq_len)
        texts.append(item["text"])
        paths.append(item["image_path"])
        
        if has_targets:
            target_tensor = item["targets"]
            target_list.append(target_tensor)
            t_len = len(target_tensor)
            target_lengths.append(t_len)
            
    input_lengths_tensor = torch.tensor(input_lengths, dtype=torch.long)
    
    result = {
        "images": padded_images,
        "input_lengths": input_lengths_tensor,
        "texts": texts,
        "image_paths": paths
    }
    
    if has_targets:
        # PyTorch CTCLoss accepts 1D concatenated targets
        concatenated_targets = torch.cat(target_list) if target_list else torch.empty(0, dtype=torch.long)
        target_lengths_tensor = torch.tensor(target_lengths, dtype=torch.long)
        
        # Ensure input_lengths >= target_lengths for CTCLoss stability
        input_lengths_tensor = torch.maximum(input_lengths_tensor, target_lengths_tensor)
        result["input_lengths"] = input_lengths_tensor
        result["targets"] = concatenated_targets
        result["target_lengths"] = target_lengths_tensor
        
    return result
