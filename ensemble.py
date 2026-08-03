#!/usr/bin/env python3
"""
ensemble.py
Averages rendered images from multiple training runs to reduce floaters
and boost PSNR/SSIM on the private set.

Usage:
  python ensemble.py --dirs results_seed1 results_seed2 --out results
"""

import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import os

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dirs", nargs="+", required=True, help="Input result directories to ensemble")
    parser.add_argument("--out", type=Path, default=Path("results"), help="Output directory")
    parser.add_argument("--jpeg-quality", type=int, default=98, help="Final JPEG quality (default: 98)")
    args = parser.parse_args()

    if len(args.dirs) < 2:
        print("Error: Need at least 2 directories to ensemble.")
        return

    base_dir = Path(args.dirs[0])
    args.out.mkdir(parents=True, exist_ok=True)

    # Find all images in the first directory
    image_paths = list(base_dir.rglob("*.*"))
    image_paths = [p for p in image_paths if p.suffix.lower() in [".jpg", ".jpeg", ".png"]]

    print(f"Found {len(image_paths)} images to ensemble...")

    for img_path in image_paths:
        rel_path = img_path.relative_to(base_dir)
        
        # Collect this image from all directories
        images = []
        for d in args.dirs:
            p = Path(d) / rel_path
            if p.exists():
                images.append(np.array(Image.open(p).convert("RGB"), dtype=np.float32))
            else:
                print(f"Warning: Missing {p}")
        
        if not images:
            continue
            
        # Average
        avg_img = np.mean(images, axis=0).astype(np.uint8)
        
        # Save
        out_path = args.out / rel_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save as JPEG with specified quality
        Image.fromarray(avg_img).save(out_path, quality=args.jpeg_quality, subsampling=0)

    print(f"\nEnsemble complete! Averaged images saved to {args.out}")

if __name__ == "__main__":
    main()
