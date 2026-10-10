import cv2
import json
import torch
import numpy as np
from torch.utils.data import Dataset

def apply_clahe(img):
    """
    Contrast Limited Adaptive Histogram Equalization
    Enhances the contrast of faint text.
    """
    # Create a CLAHE object
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img)

class MuharafDataset(Dataset):
    def __init__(self, json_path, split="train", use_clahe=False, img_height=32):
        self.use_clahe = use_clahe
        self.img_height = img_height
        self.samples = []
        
        # Load the annotations
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        # Parse nested layout
        if split in data:
            for page in data[split]:
                for line in page["lines"]:
                    self.samples.append(line)
        
    def __len__(self):
        return len(self.samples)
        
    def __getitem__(self, idx):
        sample = self.samples[idx]
        img_path = sample["image_path"]
        text = sample["text"]
        
        # Load image as grayscale
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        
        # Check for missing data
        if img is None:
            img = np.zeros((self.img_height, 100), dtype=np.uint8)
            
        # Enhance contrast
        if self.use_clahe:
            img = apply_clahe(img)
            
        # Resize and scale
        h, w = img.shape
        new_w = int(w * (self.img_height / h))
        img = cv2.resize(img, (new_w, self.img_height))
        
        # Convert to tensor format
        img = img.astype(np.float32) / 255.0
        img_tensor = torch.from_numpy(img).unsqueeze(0) # Add channel dim
        
        return img_tensor, text
