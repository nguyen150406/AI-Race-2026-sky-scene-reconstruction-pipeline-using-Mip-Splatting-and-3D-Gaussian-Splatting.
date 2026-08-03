#!/usr/bin/env python3
"""
generate_sky_masks.py
=====================
Uses OneFormer (Cityscapes) to generate binary sky masks for all training images.
0 = Sky, 255 = Everything else.
Masks are saved as '{image_name}_mask.png' alongside the original images in train_undistorted.
"""

import argparse
import os
import sys
from pathlib import Path
from tqdm import tqdm
from PIL import Image
import torch
import numpy as np

try:
    from transformers import OneFormerProcessor, OneFormerForUniversalSegmentation
except ImportError:
    print("Error: transformers library not found.")
    print("Please run: pip install transformers scipy")
    sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Generate sky masks for training images.")
    parser.add_argument("--data-root", type=str, default="data/phase1", help="Path to phase1 data.")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    if not data_root.exists():
        print(f"Data root {data_root} not found.")
        return

    print("Loading OneFormer (Cityscapes)...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = "shi-labs/oneformer_cityscapes_swin_large"
    
    processor = OneFormerProcessor.from_pretrained(model_name)
    model = OneFormerForUniversalSegmentation.from_pretrained(model_name, use_safetensors=True).to(device)
    model.eval()

    SKY_CLASS_ID = 10  # Cityscapes class 10 is 'sky'

    scenes = []
    for set_dir in ["public_set", "private_set1"]:
        set_path = data_root / set_dir
        if set_path.is_dir():
            for scene_path in set_path.iterdir():
                if scene_path.is_dir():
                    scenes.append(scene_path)
    
    for scene_path in scenes:
        images_dir = scene_path / "train_undistorted" / "images"
        if not images_dir.exists():
            continue
            
        print(f"\nProcessing scene: {scene_path.name}")
        image_files = [
            f for f in images_dir.glob("*") 
            if f.suffix.lower() in [".jpg", ".jpeg", ".png"] and not f.name.endswith("_mask.png")
        ]
        
        for img_path in tqdm(image_files, desc="Masking"):
            mask_path = img_path.with_name(img_path.stem + "_mask.png")
            if mask_path.exists():
                continue
                
            image = Image.open(img_path).convert("RGB")
            
            with torch.no_grad():
                inputs = processor(images=image, task_inputs=["semantic"], return_tensors="pt")
                inputs = {k: v.to(device) for k, v in inputs.items()}
                outputs = model(**inputs)
                predicted_map = processor.post_process_semantic_segmentation(
                    outputs, target_sizes=[image.size[::-1]]
                )[0]
            
            pred_np = predicted_map.cpu().numpy()
            
            # Mask is 0 for sky, 255 for everything else
            binary_mask = np.where(pred_np == SKY_CLASS_ID, 0, 255).astype(np.uint8)
            
            mask_img = Image.fromarray(binary_mask, mode="L")
            mask_img.save(mask_path)

if __name__ == "__main__":
    main()
