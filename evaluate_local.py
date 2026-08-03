#!/usr/bin/env python3
"""
evaluate_local.py  –  AI Race 2026 | Local Metric Evaluation
=============================================================
Compute PSNR, SSIM, and LPIPS locally against ground-truth test images.

Mirrors the server-side evaluation formula:
    Score = 0.4 × (1 − LPIPS) + 0.3 × SSIM + 0.3 × PSNR_norm

Usage
-----
    # Evaluate all scenes:
    python evaluate_local.py

    # Specific scenes:
    python evaluate_local.py --scenes hcm0031 HCM0181

    # Custom directories:
    python evaluate_local.py --results-root results_v2 --gt-root data/phase1
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image as PILImage
from torchvision import transforms

# ── Configuration ─────────────────────────────────────────────────────────────

DATA_ROOT    = Path("data/phase1")
SET_DIRS     = ["public_set", "private_set1"]
RESULTS_ROOT = Path("results")

# PSNR normalisation range for score computation.
# Server uses: PSNR_norm = clip((psnr - psnr_min) / (psnr_max - psnr_min), 0, 1)
# These values are typical for the competition; adjust if the server uses different bounds.
PSNR_MIN = 0.0
PSNR_MAX = 50.0

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
#  Metrics
# ══════════════════════════════════════════════════════════════════════════════

def compute_psnr(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """Compute PSNR between two [0, 1] tensors."""
    mse = ((pred - gt) ** 2).mean().item()
    if mse < 1e-10:
        return 50.0
    return 10.0 * np.log10(1.0 / mse)


def compute_ssim_torch(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """
    Compute SSIM using a simple sliding-window implementation.
    pred, gt: (1, 3, H, W) float tensors in [0, 1].
    """
    try:
        from skimage.metrics import structural_similarity
        pred_np = pred.squeeze(0).permute(1, 2, 0).cpu().numpy()
        gt_np = gt.squeeze(0).permute(1, 2, 0).cpu().numpy()
        return structural_similarity(gt_np, pred_np, channel_axis=2, data_range=1.0)
    except ImportError:
        # Fallback: simple MSE-based approximation (not ideal but functional)
        log.warning("skimage not found – using MSE-based SSIM approximation.")
        mse = ((pred - gt) ** 2).mean().item()
        return max(0.0, 1.0 - mse * 10.0)


# ══════════════════════════════════════════════════════════════════════════════
#  Scene discovery
# ══════════════════════════════════════════════════════════════════════════════

def find_gt_scenes(data_root: Path, set_dirs: list[str]) -> dict[str, Path]:
    """Return a dict mapping scene_id → path to its GT test images directory."""
    scenes = {}
    
    def has_images(directory: Path) -> bool:
        exts = ("*.png", "*.jpg", "*.jpeg", "*.PNG", "*.JPG", "*.JPEG")
        for ext in exts:
            if any(directory.glob(ext)):
                return True
        return False

    for set_name in set_dirs:
        set_path = data_root / set_name
        if not set_path.is_dir():
            continue
        for candidate in sorted(set_path.iterdir()):
            if not candidate.is_dir() or candidate.name.startswith("."):
                continue
            gt_dir = candidate / "test" / "images"
            if gt_dir.is_dir() and has_images(gt_dir):
                scenes[candidate.name] = gt_dir
            else:
                # Some datasets may store GT images directly in test/
                gt_dir_alt = candidate / "test"
                if gt_dir_alt.is_dir() and has_images(gt_dir_alt):
                    scenes[candidate.name] = gt_dir_alt
    return scenes


# ══════════════════════════════════════════════════════════════════════════════
#  Evaluation
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_scene(
    scene_id: str,
    pred_dir: Path,
    gt_dir: Path,
    lpips_fn: torch.nn.Module,
    to_tensor: transforms.ToTensor,
    device: torch.device,
) -> dict:
    """Compute per-image metrics for one scene."""
    psnrs, ssims, lpips_vals = [], [], []
    missing = []

    gt_images = set()
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.PNG", "*.JPG", "*.JPEG"):
        gt_images.update(gt_dir.glob(ext))
    gt_images = sorted(list(gt_images))

    for gt_path in gt_images:
        pred_path = pred_dir / gt_path.name
        if not pred_path.exists():
            # Try without extension match
            stem = gt_path.stem
            candidates = list(pred_dir.glob(f"{stem}.*"))
            if candidates:
                pred_path = candidates[0]
            else:
                missing.append(gt_path.name)
                continue

        gt_img = to_tensor(PILImage.open(gt_path).convert("RGB")).to(device).unsqueeze(0)
        pred_img = to_tensor(PILImage.open(pred_path).convert("RGB")).to(device).unsqueeze(0)

        # Resize pred to match GT if dimensions differ
        if pred_img.shape != gt_img.shape:
            pred_img = torch.nn.functional.interpolate(
                pred_img, size=gt_img.shape[2:], mode="bilinear", align_corners=False
            )

        # PSNR
        psnr_val = compute_psnr(pred_img, gt_img)
        psnrs.append(psnr_val)

        # SSIM
        ssim_val = compute_ssim_torch(pred_img, gt_img)
        ssims.append(ssim_val)

        # LPIPS
        with torch.no_grad():
            lp = lpips_fn(pred_img * 2 - 1, gt_img * 2 - 1).item()
        lpips_vals.append(lp)

    if missing:
        log.warning("  Scene '%s': %d GT images had no matching prediction: %s",
                     scene_id, len(missing), missing[:5])

    return {
        "scene_id": scene_id,
        "n_evaluated": len(psnrs),
        "n_missing": len(missing),
        "psnr_mean": float(np.mean(psnrs)) if psnrs else 0.0,
        "ssim_mean": float(np.mean(ssims)) if ssims else 0.0,
        "lpips_mean": float(np.mean(lpips_vals)) if lpips_vals else 1.0,
        "psnr_all": psnrs,
        "ssim_all": ssims,
        "lpips_all": lpips_vals,
    }


def compute_score(psnr: float, ssim: float, lpips: float,
                  psnr_min: float = PSNR_MIN, psnr_max: float = PSNR_MAX) -> float:
    """
    Compute the competition score.
    Score = 0.4 × (1 − LPIPS) + 0.3 × SSIM + 0.3 × PSNR_norm
    """
    psnr_norm = np.clip((psnr - psnr_min) / (psnr_max - psnr_min), 0, 1)
    return 0.4 * (1 - lpips) + 0.3 * ssim + 0.3 * psnr_norm


# ══════════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Local evaluation: compute PSNR/SSIM/LPIPS against GT test images.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-root", type=Path, default=DATA_ROOT,
                   help="Root directory containing GT data.")
    p.add_argument("--sets", nargs="+", default=SET_DIRS,
                   help="Set sub-directories to scan for GT images.")
    p.add_argument("--results-root", type=Path, default=RESULTS_ROOT,
                   help="Root directory containing rendered predictions.")
    p.add_argument(
        "--scenes",
        nargs="+",
        default=None,
        metavar="SCENE_ID",
        help="Process only these scene IDs (case-insensitive). Default: all scenes.",
    )
    p.add_argument(
        "--public",
        action="store_true",
        help="Evaluate only the public_set.",
    )
    p.add_argument(
        "--private",
        action="store_true",
        help="Evaluate only the private_set1.",
    )
    p.add_argument("--output-json", type=Path, default=None,
                   help="Write per-scene metrics to this JSON file.")
    p.add_argument("--lpips-net", type=str, default="alex",
                   choices=["alex", "vgg"],
                   help="LPIPS backbone network.")
    return p.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    args = parse_args()
    
    # Process public/private flags
    if args.public and not args.private:
        args.sets = ["public_set"]
    elif args.private and not args.public:
        args.sets = ["private_set1"]
    elif args.public and args.private:
        args.sets = ["public_set", "private_set1"]

    # Discover GT scenes
    gt_scenes = find_gt_scenes(args.data_root, args.sets)
    if not gt_scenes:
        log.error("No GT test images found under %s", args.data_root)
        sys.exit(1)

    # Filter by requested scenes
    if args.scenes:
        requested = {s.lower() for s in args.scenes}
        gt_scenes = {k: v for k, v in gt_scenes.items() if k.lower() in requested}
        if not gt_scenes:
            log.error("None of the requested scenes have GT images: %s", args.scenes)
            sys.exit(1)

    log.info("Found %d scene(s) with GT images.", len(gt_scenes))

    # Determine available device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        log.warning("CUDA not detected. Running evaluation on CPU (this may be slower).")
    else:
        log.info("Running evaluation on %s", device)

    # Initialise LPIPS
    try:
        import lpips
        lpips_fn = lpips.LPIPS(net=args.lpips_net).to(device).eval()
    except ImportError:
        log.error("lpips package not found. Install: pip install lpips")
        sys.exit(1)

    to_tensor = transforms.ToTensor()

    # Evaluate each scene
    all_results = []
    total_psnrs, total_ssims, total_lpips = [], [], []

    for scene_id, gt_dir in sorted(gt_scenes.items()):
        pred_dir = args.results_root / scene_id
        if not pred_dir.is_dir():
            log.warning("No predictions found for scene '%s' at %s – skipping.",
                        scene_id, pred_dir)
            continue

        log.info("Evaluating scene: %s", scene_id)
        result = evaluate_scene(scene_id, pred_dir, gt_dir, lpips_fn, to_tensor, device)

        score = compute_score(result["psnr_mean"], result["ssim_mean"], result["lpips_mean"])
        result["score"] = score

        log.info("  %-12s | PSNR: %.2f | SSIM: %.4f | LPIPS: %.4f | Score: %.3f  (%d images)",
                 scene_id, result["psnr_mean"], result["ssim_mean"],
                 result["lpips_mean"], score, result["n_evaluated"])

        all_results.append(result)
        total_psnrs.extend(result["psnr_all"])
        total_ssims.extend(result["ssim_all"])
        total_lpips.extend(result["lpips_all"])

    # ── Aggregate ─────────────────────────────────────────────────────────────
    if total_psnrs:
        agg_psnr = float(np.mean(total_psnrs))
        agg_ssim = float(np.mean(total_ssims))
        agg_lpips = float(np.mean(total_lpips))
        agg_score = compute_score(agg_psnr, agg_ssim, agg_lpips)

        log.info("=" * 70)
        log.info("AGGREGATE (%d scenes, %d images):", len(all_results), len(total_psnrs))
        log.info("  PSNR  : %.2f", agg_psnr)
        log.info("  SSIM  : %.4f", agg_ssim)
        log.info("  LPIPS : %.4f", agg_lpips)
        log.info("  SCORE : %.3f", agg_score)
        log.info("=" * 70)
    else:
        log.warning("No images were evaluated.")

    # ── Save JSON ─────────────────────────────────────────────────────────────
    if args.output_json:
        # Remove per-image lists for cleaner output
        clean_results = []
        for r in all_results:
            clean = {k: v for k, v in r.items() if not k.endswith("_all")}
            clean_results.append(clean)

        output = {
            "aggregate": {
                "psnr": agg_psnr if total_psnrs else None,
                "ssim": agg_ssim if total_ssims else None,
                "lpips": agg_lpips if total_lpips else None,
                "score": agg_score if total_psnrs else None,
                "n_scenes": len(all_results),
                "n_images": len(total_psnrs),
            },
            "per_scene": clean_results,
        }

        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w") as f:
            json.dump(output, f, indent=2)
        log.info("Metrics saved to: %s", args.output_json)


if __name__ == "__main__":
    main()
