import os
import cv2
import json
import random
import numpy as np
import xml.etree.ElementTree as ET
from pathlib import Path

def parse_page_xml(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    lines = []
    
    for elem in root.iter():
        if 'TextLine' in elem.tag:
            coords = None
            text = ""
            for child in elem:
                if 'Coords' in child.tag:
                    coords_str = child.attrib.get('points', '')
                    if coords_str:
                        pts = []
                        for pt in coords_str.split():
                            if ',' in pt:
                                x, y = map(float, pt.split(','))
                                pts.append([int(x), int(y)])
                        coords = np.array(pts, dtype=np.int32)
                elif 'TextEquiv' in child.tag:
                    for text_child in child:
                        if 'Unicode' in text_child.tag and text_child.text:
                            text = text_child.text.strip()
            
            # Filter invalid lines
            if coords is not None and len(coords) >= 3 and text:
                lines.append({"coords": coords, "text": text})
    return lines

def crop_polygon(img, pts):
    # Extract bounding box
    rect = cv2.boundingRect(pts)
    x, y, w, h = rect
    cropped = img[y:y+h, x:x+w].copy()
    
    # Apply polygon mask
    pts = pts - pts.min(axis=0) 
    mask = np.zeros(cropped.shape[:2], np.uint8)
    cv2.drawContours(mask, [pts], -1, (255, 255, 255), -1, cv2.LINE_AA)
    
    res = cv2.bitwise_and(cropped, cropped, mask=mask)
    
    bg = np.ones_like(cropped, np.uint8) * 255
    cv2.bitwise_not(bg, bg, mask=mask)
    res = res + bg
    return res

def prepare_data(raw_dir, out_file, output_images_dir, output_labels_dir):
    raw_path = Path(raw_dir)
    out_img_path = Path(output_images_dir)
    out_label_path = Path(output_labels_dir)
    
    out_img_path.mkdir(parents=True, exist_ok=True)
    out_label_path.mkdir(parents=True, exist_ok=True)
    
    images = sorted([p for p in raw_path.rglob("*") if p.suffix.lower() in [".jpg", ".jpeg", ".png"]])
    pages = {}
    total_lines = 0
    dropped_lines = 0
    
    for img_path in images:
        xml_path = img_path.with_suffix('.xml')
        if not xml_path.exists():
            continue
            
        img = cv2.imread(str(img_path))
        if img is None:
            continue
            
        page_id = img_path.stem
        lines = parse_page_xml(xml_path)
        
        if not lines:
            continue
            
        if page_id not in pages:
            pages[page_id] = []
            
        for i, line in enumerate(lines):
            # Crop polygon
            cropped_img = crop_polygon(img, line["coords"])
            
            # Validate crop dimensions
            if len(line["text"]) < 2 or cropped_img.shape[0] < 5 or cropped_img.shape[1] < 5:
                dropped_lines += 1
                continue
                
            # Generate paths
            base_name = f"{page_id}_line_{i}"
            img_save_path = out_img_path / f"{base_name}.png"
            txt_save_path = out_label_path / f"{base_name}.txt"
            
            # Save image
            cv2.imwrite(str(img_save_path), cropped_img)
            
            # Save label
            with open(txt_save_path, 'w', encoding='utf-8') as f:
                f.write(line["text"])
            
            # Update metadata
            pages[page_id].append({
                "image_path": img_save_path.as_posix(),
                "label_path": txt_save_path.as_posix(),
                "text": line["text"]
            })
            total_lines += 1

    if not pages:
        print(f"No valid image/xml pairs found in {raw_dir}")
        return

    # Create dataset splits
    page_ids = list(pages.keys())
    random.seed(42)
    random.shuffle(page_ids)
    
    n = len(page_ids)
    train_end = int(0.8 * n)
    val_end = int(0.9 * n)
    
    def build_split(ids):
        return [{"page_id": pid, "lines": pages[pid]} for pid in ids]

    annotations = {
        "train": build_split(page_ids[:train_end]),
        "val": build_split(page_ids[train_end:val_end]),
        "test": build_split(page_ids[val_end:]),
        "metadata": {
            "total_pages": len(page_ids),
            "total_lines_kept": total_lines,
            "total_lines_dropped": dropped_lines,
            "splits": {
                "train_pages": len(page_ids[:train_end]),
                "val_pages": len(page_ids[train_end:val_end]),
                "test_pages": len(page_ids[val_end:])
            }
        }
    }
    
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(annotations, f, ensure_ascii=False, indent=2)
        
    print(f"Annotations saved to {out_file}")
    print(f"Processed {len(page_ids)} pages. Kept {total_lines} lines. Dropped {dropped_lines} bad/empty lines.")
    print(f"--- Split Sizes ---")
    print(f"Train:      {len(page_ids[:train_end])} pages")
    print(f"Validation: {len(page_ids[train_end:val_end])} pages")
    print(f"Test:       {len(page_ids[val_end:])} pages")
    print(f"-------------------")

if __name__ == "__main__":
    prepare_data(
        raw_dir="dataset/data", 
        out_file="dataset/annotations.json",
        output_images_dir="dataset/images",
        output_labels_dir="dataset/labels"
    )
