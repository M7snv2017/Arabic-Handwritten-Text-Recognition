import json
import cv2
import matplotlib.pyplot as plt
from image_Preprocessing import apply_clahe

def main():
    json_path = "dataset/annotations.json"
    
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print("Please run data_preparing.py first!")
        return

    # Load metadata
    meta = data["metadata"]
    print("--- Dataset Statistical Info ---")
    print(f"Total Pages: {meta['total_pages']}")
    print(f"Total Lines Kept: {meta['total_lines_kept']}")
    print(f"Total Lines Dropped: {meta.get('total_lines_dropped', 0)}")
    print(f"Train Pages: {meta['splits']['train_pages']}")
    print(f"Validation Pages: {meta['splits']['val_pages']}")
    print(f"Test Pages: {meta['splits']['test_pages']}")
    print("--------------------------------")

    # Initialize preview sample
    sample_path = None
    if len(data["train"]) > 0 and len(data["train"][0]["lines"]) > 0:
        sample_path = data["train"][0]["lines"][0]["image_path"]
        
    if sample_path:
        print(f"\nVisualizing preprocessing for: {sample_path}")
        # Load test image
        img_color = cv2.imread(sample_path)
        
        if img_color is not None:
            # Process color spaces
            img_rgb = cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB)
            img_gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)
            img_clahe = apply_clahe(img_gray)
            
            plt.figure(figsize=(15, 4))
            
            plt.subplot(1, 3, 1)
            plt.title("1. Raw Original Image")
            plt.imshow(img_rgb)
            plt.axis('off')
            
            plt.subplot(1, 3, 2)
            plt.title("2. Baseline (Without CLAHE)")
            plt.imshow(img_gray, cmap='gray')
            plt.axis('off')
            
            plt.subplot(1, 3, 3)
            plt.title("3. Experimental (With CLAHE)")
            plt.imshow(img_clahe, cmap='gray')
            plt.axis('off')
            
            # Save output artifact
            plt.savefig("dataset/middle_milestone_preview.png")
            print("Visualization saved to dataset/middle_milestone_preview.png")
        else:
            print(f"Could not load image: {sample_path}")

if __name__ == "__main__":
    main()
