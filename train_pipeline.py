#!/usr/bin/env python3
"""
train_pipeline.py  –  AI Race 2026 | 3D Gaussian Splatting
===========================================================
Iterates over every scene found under the configured DATA_ROOT directories
and trains a 3D-GS model for each one using the official train.py.

Usage
-----
    # From the project root (after `source .env`):
    python train_pipeline.py [OPTIONS]

    # Train only specific scenes:
    python train_pipeline.py --scenes hcm0031 HCM0181

    # Override iteration count:
    python train_pipeline.py --iterations 30000

    # Dry-run (print commands without executing):
    python train_pipeline.py --dry-run

Directory contract
------------------
    data/
      <set_name>/           (e.g. public_set, private_set1)
        <scene_id>/         (e.g. hcm0031, HCM0181)
          train/
            images/         ← RGB training frames
            sparse/0/       ← COLMAP cameras.bin + images.bin + points3D.bin
          test/
            test_poses.csv  ← target render poses (Step 3)

Output
------
    output/<scene_id>/      ← gaussian-splatting writes its output here
      point_cloud/
        iteration_<N>/
          point_cloud.ply   ← trained Gaussian model
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

# ── Configuration ─────────────────────────────────────────────────────────────

# Root of the competition data (relative to this script's directory)
DATA_ROOT = Path("data/phase1")

# Sub-directories within DATA_ROOT that contain individual scene folders.
# Add more set names here if new phases/sets are added.
SET_DIRS = ["public_set", "private_set1"]

# Path to Mip-Splatting train.py (primary backbone for anti-aliased rendering)
GS_TRAIN_SCRIPT = Path("mip-splatting/train.py")

# Path to Mip-Splatting's create_fused_ply.py (bakes 3D filter into PLY)
FUSE_PLY_SCRIPT = Path("mip-splatting/create_fused_ply.py")

# Where trained outputs will be written (one sub-folder per scene)
OUTPUT_ROOT = Path("output")

# Default training iterations.
# 7000  = fast baseline (~15 min/scene on RTX 3090)
# 30000 = stock production value
# 45000 = optimised for competition (thin structures, telecom towers)
DEFAULT_ITERATIONS = 45000

# ── Optimised hyperparameters for AI Race 2026 ────────────────────────────────
# These are passed as CLI flags to mip-splatting/train.py.
# They override the defaults defined in arguments/OptimizationParams.
#
# Lower densify_grad_threshold  → more Gaussians along thin tower edges/wires.
# Extended densify_until_iter   → more densification cycles for the new splats.
# Higher opacity_reset_interval → less aggressive reset, better splat stability.
# position_lr_max_steps tracks  → iterations so the LR schedule decays correctly.
DENSIFY_GRAD_THRESHOLD = 0.00025      # default: 0.0002
RANDOM_BACKGROUND      = False        # DISABLED: causes train/test bg mismatch → PSNR drop
LAMBDA_DSSIM           = 0.2          # REVERTED from 0.3: recovers L1→PSNR accuracy
DENSIFY_UNTIL_ITER     = 20000        # default: 15000
OPACITY_RESET_INTERVAL = 4000         # default: 3000

# ── New loss terms (AI Race 2026 optimisation) ────────────────────────────────
# LPIPS perceptual loss – directly optimises 40% of competition score.
# Opacity entropy – pushes opacities to 0/1, kills floaters cleanly.
LAMBDA_LPIPS           = 0.10         # VGG LPIPS weight in training loss
LPIPS_START_ITER       = 5000         # start after geometry stabilises
LPIPS_EVERY_K          = 5            # compute every K iters (memory savings)
LAMBDA_ENTROPY         = 0.01         # opacity entropy regularisation weight
ENTROPY_START_ITER     = 20000        # start after densification ends

# Resolution flags (None = use images at their native resolution).
# If your training images are already downsampled 1/4 (as noted in README),
# set this to 1 so the trainer does NOT downscale them further.
RESOLUTION_FLAG = 1   # -r 1  →  use images as-is

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Helpers ───────────────────────────────────────────────────────────────────

def find_scenes(data_root: Path, set_dirs: list[str]) -> list[tuple[str, Path]]:
    """Return a sorted list of (scene_id, scene_path) pairs.

    A valid scene directory must contain:
      • train/images/   – at least one image file
      • train/sparse/0/ – COLMAP binary files
      • test/test_poses.csv
    """
    scenes: list[tuple[str, Path]] = []

    for set_name in set_dirs:
        set_path = data_root / set_name
        if not set_path.is_dir():
            log.warning("Set directory not found: %s – skipping.", set_path)
            continue

        for candidate in sorted(set_path.iterdir()):
            if not candidate.is_dir():
                continue
            if candidate.name.startswith("."):
                continue

            # Validate expected sub-structure
            train_dir  = candidate / "train"
            images_dir = train_dir / "images"
            sparse_dir = train_dir / "sparse" / "0"
            csv_file   = candidate / "test" / "test_poses.csv"

            missing = []
            if not images_dir.is_dir():
                missing.append(str(images_dir))
            if not sparse_dir.is_dir():
                missing.append(str(sparse_dir))
            if not csv_file.is_file():
                missing.append(str(csv_file))

            if missing:
                log.warning(
                    "Scene '%s' is missing: %s – skipping.",
                    candidate.name,
                    ", ".join(missing),
                )
                continue

            scenes.append((candidate.name, candidate))

    return scenes


def get_source_path(scene_path: Path) -> Path:
    """
    Return the training source path for a scene.

    Prefers  train_undistorted/  (PINHOLE, compatible with 3D-GS) over  train/
    (which may use SIMPLE_RADIAL and will cause 3D-GS to abort).

    Run  python undistort_scenes.py  first to create  train_undistorted/.
    """
    undistorted = scene_path / "train_undistorted"
    if (
        (undistorted / "images").is_dir()
        and (undistorted / "sparse" / "0").is_dir()
    ):
        return undistorted

    # Fall back to train/ but warn that 3D-GS may abort on SIMPLE_RADIAL.
    log.warning(
        "Scene '%s': train_undistorted/ not found. Using train/ directly. "
        "If cameras.bin is SIMPLE_RADIAL, run  python undistort_scenes.py  first.",
        scene_path.name,
    )
    return scene_path / "train"


def _get_python_executable() -> str:
    """
    Return the Python executable that owns the currently installed packages.

    On Google Colab, `sys.executable` is sometimes `/usr/bin/python3` (the
    system Python) while pip installs packages into a different interpreter
    (e.g. `/usr/local/bin/python3` or a virtualenv).  Using the wrong one
    causes  ModuleNotFoundError  for diff_gaussian_rasterization / simple_knn.

    We prefer, in order:
      1. The explicit path from the PYTHON env var (set by Colab's venv).
      2. The interpreter that can actually import diff_gaussian_rasterization.
      3. sys.executable as a last resort.
    """
    # If an explicit override is set, honour it.
    env_python = os.environ.get("PYTHON", "")
    if env_python and Path(env_python).is_file():
        return env_python

    # Try common Colab interpreter paths.
    candidates = [
        sys.executable,
        "/usr/local/bin/python3",
        "/opt/conda/bin/python3",
        "/usr/bin/python3",
    ]
    for candidate in candidates:
        if not Path(candidate).is_file():
            continue
        result = subprocess.run(
            [candidate, "-c", "import diff_gaussian_rasterization"],
            capture_output=True,
        )
        if result.returncode == 0:
            return candidate

    # Nothing found – fall back and let the error surface naturally.
    return sys.executable


def build_train_command(
    scene_id: str,
    scene_path: Path,
    output_root: Path,
    gs_train: Path,
    iterations: int,
    python_exe: str,
    *,
    densify_grad_threshold: float = DENSIFY_GRAD_THRESHOLD,
    random_background: bool = RANDOM_BACKGROUND,
    lambda_dssim: float = LAMBDA_DSSIM,
    densify_until_iter: int = DENSIFY_UNTIL_ITER,
    opacity_reset_interval: int = OPACITY_RESET_INTERVAL,
    lambda_lpips: float = LAMBDA_LPIPS,
    lpips_start_iter: int = LPIPS_START_ITER,
    lpips_every_k: int = LPIPS_EVERY_K,
    lambda_entropy: float = LAMBDA_ENTROPY,
    entropy_start_iter: int = ENTROPY_START_ITER,
) -> list[str]:
    """Construct the full `python train.py ...` command for one scene."""
    # Prefer train_undistorted/ (PINHOLE) → falls back to train/ with a warning.
    source_path = get_source_path(scene_path)
    model_path  = output_root / scene_id  # where Mip-Splatting writes its checkpoints
    log.info("  Source path: %s", source_path)

    # Save a mid-run checkpoint so we can inspect progress, plus the final one.
    mid_iter = max(1000, iterations // 7)
    save_iters = [str(mid_iter), str(iterations)]

    cmd = [
        python_exe,
        str(gs_train),
        # ── Required args ────────────────────────────────
        "--source_path", str(source_path.resolve()),
        "--model_path",  str(model_path.resolve()),
        # ── Resolution ───────────────────────────────────
        "-r", str(RESOLUTION_FLAG),
        # ── Iteration budget ─────────────────────────────
        "--iterations", str(iterations),
        # ── LR schedule: position_lr_max_steps must track total iterations
        # so the exponential decay doesn't plateau early.
        "--position_lr_max_steps", str(iterations),
        # ── Densification tuning ─────────────────────────
        "--densify_grad_threshold", str(densify_grad_threshold),
        "--densify_until_iter",     str(densify_until_iter),
        "--opacity_reset_interval", str(opacity_reset_interval),
        # ── Loss tuning ──────────────────────────────────
        "--lambda_dssim", str(lambda_dssim),
        # ── LPIPS perceptual loss ─────────────────────────
        "--lambda_lpips",      str(lambda_lpips),
        "--lpips_start_iter",   str(lpips_start_iter),
        "--lpips_every_k",      str(lpips_every_k),
        # ── Opacity entropy regularisation ────────────────
        "--lambda_entropy",     str(lambda_entropy),
        "--entropy_start_iter", str(entropy_start_iter),
        # ── Checkpointing ────────────────────────────────
        "--save_iterations", *save_iters,
    ]

    # ── Random background (flag-style argument) ──────────
    if random_background:
        cmd.append("--random_background")

    return cmd


def _build_subprocess_env() -> dict:
    """
    Build an environment dict for subprocess calls.

    Explicitly propagates PYTHONPATH so that both train_pipeline.py and the
    train.py subprocess it spawns can import gaussian-splatting modules and
    the CUDA extensions (diff_gaussian_rasterization, simple_knn).
    """
    env = os.environ.copy()

    # Find the gaussian-splatting directory (same logic as GS_TRAIN_SCRIPT).
    gs_dir = Path(GS_TRAIN_SCRIPT).parent.resolve()

    existing_pp = env.get("PYTHONPATH", "")
    parts = [p for p in existing_pp.split(":") if p]  # strip empty entries
    if str(gs_dir) not in parts:
        parts.insert(0, str(gs_dir))
    env["PYTHONPATH"] = ":".join(parts)

    return env


def run_training(
    scene_id: str,
    cmd: list[str],
    dry_run: bool = False,
) -> bool:
    """Execute the training command and return True on success."""
    log.info("=" * 60)
    log.info("Training scene: %s", scene_id)
    log.info("Command: %s", " ".join(cmd))

    if dry_run:
        log.info("[DRY RUN] Command not executed.")
        return True

    env = _build_subprocess_env()
    t0  = time.monotonic()
    try:
        subprocess.run(
            cmd,
            check=True,
            env=env,
            # stdout/stderr stream directly so progress bars are live.
            stdout=None,
            stderr=None,
        )
        elapsed = timedelta(seconds=int(time.monotonic() - t0))
        log.info("✓ Scene '%s' trained successfully in %s.", scene_id, elapsed)
        return True

    except subprocess.CalledProcessError as exc:
        elapsed = timedelta(seconds=int(time.monotonic() - t0))
        log.error(
            "✗ Scene '%s' FAILED after %s (return code %d). "
            "Scroll up to see the Python traceback from train.py.",
            scene_id, elapsed, exc.returncode,
        )
        return False

    except KeyboardInterrupt:
        log.warning("Interrupted by user – stopping pipeline.")
        raise


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Automated 3D Gaussian Splatting training loop for AI Race 2026.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--data-root",
        type=Path,
        default=DATA_ROOT,
        help="Root directory containing the set sub-directories.",
    )
    p.add_argument(
        "--sets",
        nargs="+",
        default=SET_DIRS,
        metavar="SET",
        help="Which set sub-directories to scan (e.g. public_set private_set1).",
    )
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
        help="Train only the public_set.",
    )
    p.add_argument(
        "--private",
        action="store_true",
        help="Train only the private_set1.",
    )
    p.add_argument(
        "--iterations",
        type=int,
        default=DEFAULT_ITERATIONS,
        help="Number of 3D-GS training iterations.",
    )
    p.add_argument(
        "--densify-grad-threshold",
        type=float,
        default=DENSIFY_GRAD_THRESHOLD,
        help="Gradient threshold for densification (lower = more splats on thin edges).",
    )
    p.add_argument(
        "--lambda-dssim",
        type=float,
        default=LAMBDA_DSSIM,
        help="Weight of SSIM term in training loss.",
    )
    p.add_argument(
        "--no-random-bg",
        action="store_true",
        help="Disable random background during training (uses black bg instead).",
    )
    p.add_argument(
        "--lambda-lpips",
        type=float,
        default=LAMBDA_LPIPS,
        help="LPIPS perceptual loss weight in training.",
    )
    p.add_argument(
        "--lambda-entropy",
        type=float,
        default=LAMBDA_ENTROPY,
        help="Opacity entropy regularisation weight.",
    )
    p.add_argument(
        "--gs-train",
        type=Path,
        default=GS_TRAIN_SCRIPT,
        help="Path to the gaussian-splatting train.py script.",
    )
    p.add_argument(
        "--output-root",
        type=Path,
        default=OUTPUT_ROOT,
        help="Root directory for trained model outputs.",
    )
    p.add_argument(
        "--skip-existing",
        action="store_true",
        help=(
            "Skip scenes whose output directory already contains a trained "
            "point_cloud.ply at the specified iteration count."
        ),
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing them.",
    )
    return p.parse_args()


def is_already_trained(model_path: Path, iterations: int) -> bool:
    """Return True if a trained PLY already exists for this iteration."""
    ply = model_path / "point_cloud" / f"iteration_{iterations}" / "point_cloud.ply"
    return ply.is_file()

# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    # Process public/private flags
    if args.public and not args.private:
        args.sets = ["public_set"]
    elif args.private and not args.public:
        args.sets = ["private_set1"]
    elif args.public and args.private:
        args.sets = ["public_set", "private_set1"]

    # Validate that the 3D-GS train.py exists
    if not args.gs_train.is_file() and not args.dry_run:
        log.error(
            "train.py not found at '%s'. "
            "Did you run setup.sh first?",
            args.gs_train,
        )
        sys.exit(1)

    # Discover all scenes
    all_scenes = find_scenes(args.data_root, args.sets)
    if not all_scenes:
        log.error("No valid scenes found under %s.", args.data_root)
        sys.exit(1)

    # Filter by --scenes flag (case-insensitive)
    if args.scenes:
        requested = {s.lower() for s in args.scenes}
        all_scenes = [
            (sid, sp)
            for sid, sp in all_scenes
            if sid.lower() in requested
        ]
        if not all_scenes:
            log.error("None of the requested scenes were found: %s", args.scenes)
            sys.exit(1)

    log.info("Found %d scene(s) to process:", len(all_scenes))
    for sid, sp in all_scenes:
        log.info("  • %s  →  %s", sid, sp)

    # Create output root
    args.output_root.mkdir(parents=True, exist_ok=True)

    # ── Resolve the correct Python interpreter (critical on Colab) ─────────────
    python_exe = _get_python_executable()
    log.info("Using Python interpreter: %s", python_exe)

    # ── Training loop ─────────────────────────────────────────────────────────
    succeeded: list[str] = []
    failed:    list[str] = []
    skipped:   list[str] = []

    pipeline_start = time.monotonic()

    for scene_id, scene_path in all_scenes:
        model_path = args.output_root / scene_id

        # Optionally skip scenes that are already fully trained
        if args.skip_existing and is_already_trained(model_path, args.iterations):
            log.info(
                "⏭  Scene '%s' already trained at iteration %d – skipping.",
                scene_id,
                args.iterations,
            )
            skipped.append(scene_id)
            continue

        model_path.mkdir(parents=True, exist_ok=True)

        cmd = build_train_command(
            scene_id=scene_id,
            scene_path=scene_path,
            output_root=args.output_root,
            gs_train=args.gs_train,
            iterations=args.iterations,
            python_exe=python_exe,
            densify_grad_threshold=args.densify_grad_threshold,
            random_background=(not args.no_random_bg),
            lambda_dssim=args.lambda_dssim,
            lambda_lpips=args.lambda_lpips,
            lambda_entropy=args.lambda_entropy,
        )

        ok = run_training(scene_id, cmd, dry_run=args.dry_run)
        (succeeded if ok else failed).append(scene_id)

    # ── Summary ───────────────────────────────────────────────────────────────
    total_time = timedelta(seconds=int(time.monotonic() - pipeline_start))
    log.info("=" * 60)
    log.info("Pipeline complete in %s.", total_time)
    log.info("  Succeeded : %d  %s", len(succeeded), succeeded)
    log.info("  Skipped   : %d  %s", len(skipped),   skipped)
    log.info("  Failed    : %d  %s", len(failed),     failed)

    if failed:
        log.error("Some scenes failed. Review the logs above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
