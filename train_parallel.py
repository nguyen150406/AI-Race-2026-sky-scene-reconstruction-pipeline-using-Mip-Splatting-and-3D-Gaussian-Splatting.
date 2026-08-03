#!/usr/bin/env python3
"""
train_parallel.py  –  AI Race 2026 | 3D Gaussian Splatting (Multi-GPU)
====================================================================
Iterates over every scene found under the configured DATA_ROOT directories
and trains a 3D-GS model for each one, utilizing multiple GPUs in parallel.

Usage
-----
    # From the project root (after `source .env` or activating your environment):
    python train_parallel.py --gpus 0,1

    # Train only specific scenes:
    python train_parallel.py --gpus 0,1 --scenes hcm0031 HCM0181

    # Override iteration count (Default is 30000 for production):
    python train_parallel.py --gpus 0,1 --iterations 30000

Note: We assume `python undistort_scenes.py` (Cell 4c logic) has already been run.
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
from concurrent.futures import ThreadPoolExecutor, as_completed
import queue

# ── Configuration ─────────────────────────────────────────────────────────────

DATA_ROOT = Path("data/phase1")
SET_DIRS = ["public_set", "private_set1"]
GS_TRAIN_SCRIPT = Path("mip-splatting/train.py")
FUSE_PLY_SCRIPT = Path("mip-splatting/create_fused_ply.py")
OUTPUT_ROOT = Path("output")

# 45000 iterations for competition quality (thin structures, telecom towers)
DEFAULT_ITERATIONS = 45000
RESOLUTION_FLAG = 1

# ── Optimised hyperparameters for AI Race 2026 ────────────────────────────────
# Mirrors train_pipeline.py.  See comments there for rationale.
DENSIFY_GRAD_THRESHOLD = 0.00025      # default: 0.0002 (0.0002 causes OOM on 24GB at 14k iters)
RANDOM_BACKGROUND      = False        # DISABLED: causes train/test bg mismatch → PSNR drop
LAMBDA_DSSIM           = 0.2          # REVERTED from 0.3: recovers L1→PSNR accuracy
DENSIFY_UNTIL_ITER     = 20000        # default: 15000
OPACITY_RESET_INTERVAL = 4000         # default: 3000

# ── New loss terms ────────────────────────────────────────────────────────────
LAMBDA_LPIPS           = 0.10
LPIPS_START_ITER       = 5000
LPIPS_EVERY_K          = 5
LAMBDA_ENTROPY         = 0.01
ENTROPY_START_ITER     = 20000

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Helpers ───────────────────────────────────────────────────────────────────

def find_scenes(data_root: Path, set_dirs: list[str]) -> list[tuple[str, Path]]:
    """Return a sorted list of (scene_id, scene_path) pairs."""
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
    """Return the training source path for a scene, preferring train_undistorted/."""
    undistorted = scene_path / "train_undistorted"
    if (undistorted / "images").is_dir() and (undistorted / "sparse" / "0").is_dir():
        return undistorted

    log.warning(
        "Scene '%s': train_undistorted/ not found. Using train/ directly. "
        "If cameras.bin is SIMPLE_RADIAL, 3D-GS will fail.",
        scene_path.name,
    )
    return scene_path / "train"


def _get_python_executable() -> str:
    """Return the Python executable that owns the currently installed packages."""
    env_python = os.environ.get("PYTHON", "")
    if env_python and Path(env_python).is_file():
        return env_python

    candidates = [sys.executable, "/usr/local/bin/python3", "/opt/conda/bin/python3", "/usr/bin/python3"]
    for candidate in candidates:
        if not Path(candidate).is_file():
            continue
        result = subprocess.run([candidate, "-c", "import diff_gaussian_rasterization"], capture_output=True)
        if result.returncode == 0:
            return candidate

    return sys.executable


def build_train_command(scene_id: str, scene_path: Path, output_root: Path, gs_train: Path, iterations: int, python_exe: str, *, densify_grad_threshold: float = DENSIFY_GRAD_THRESHOLD, random_background: bool = RANDOM_BACKGROUND, lambda_dssim: float = LAMBDA_DSSIM, densify_until_iter: int = DENSIFY_UNTIL_ITER, opacity_reset_interval: int = OPACITY_RESET_INTERVAL, lambda_lpips: float = LAMBDA_LPIPS, lpips_start_iter: int = LPIPS_START_ITER, lpips_every_k: int = LPIPS_EVERY_K, lambda_entropy: float = LAMBDA_ENTROPY, entropy_start_iter: int = ENTROPY_START_ITER) -> list[str]:
    """Construct the full `python train.py ...` command for one scene."""
    source_path = get_source_path(scene_path)
    model_path  = output_root / scene_id
    
    mid_iter = max(1000, iterations // 7)
    save_iters = [str(mid_iter), str(iterations)]

    cmd = [
        python_exe,
        str(gs_train),
        "--source_path", str(source_path.resolve()),
        "--model_path",  str(model_path.resolve()),
        "-r", str(RESOLUTION_FLAG),
        "--iterations", str(iterations),
        "--position_lr_max_steps", str(iterations),
        # Densification tuning
        "--densify_grad_threshold", str(densify_grad_threshold),
        "--densify_until_iter",     str(densify_until_iter),
        "--opacity_reset_interval", str(opacity_reset_interval),
        # Loss tuning
        "--lambda_dssim", str(lambda_dssim),
        # LPIPS perceptual loss
        "--lambda_lpips",      str(lambda_lpips),
        "--lpips_start_iter",   str(lpips_start_iter),
        "--lpips_every_k",      str(lpips_every_k),
        # Opacity entropy regularisation
        "--lambda_entropy",     str(lambda_entropy),
        "--entropy_start_iter", str(entropy_start_iter),
        # Checkpointing
        "--save_iterations", *save_iters,
    ]

    if random_background:
        cmd.append("--random_background")

    return cmd


def _build_subprocess_env() -> dict:
    """Build an environment dict for subprocess calls."""
    env = os.environ.copy()
    gs_dir = Path(GS_TRAIN_SCRIPT).parent.resolve()

    existing_pp = env.get("PYTHONPATH", "")
    parts = [p for p in existing_pp.split(":") if p]
    if str(gs_dir) not in parts:
        parts.insert(0, str(gs_dir))
    env["PYTHONPATH"] = ":".join(parts)

    return env


def run_training_worker(scene_id: str, cmd: list[str], gpu_queue: queue.Queue, output_root: Path, iterations: int, python_exe: str, dry_run: bool = False) -> tuple[str, bool, str]:
    """Execute the training command on a specific GPU."""
    if dry_run:
        log.info("[DRY RUN] Would train %s", scene_id)
        return scene_id, True, ""

    # Wait for an available GPU
    gpu_id = gpu_queue.get()
    
    env = _build_subprocess_env()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    
    # Assign a unique port to each GPU to prevent "Address already in use" errors from the SIBR viewer
    cmd = cmd + ["--port", str(6000 + int(gpu_id))]

    log.info("▶ Started training scene: %s on GPU %s", scene_id, gpu_id)
    
    # We write logs to a file so that parallel outputs don't interleave in the console
    log_file = output_root / f"{scene_id}_train.log"
    
    t0 = time.monotonic()
    
    max_retries = 1
    attempt = 0
    while attempt <= max_retries:
        try:
            with open(log_file, "a" if attempt > 0 else "w") as f:
                if attempt > 0:
                    f.write(f"\n\n--- RETRY {attempt} with higher threshold ---\n\n")
                subprocess.run(
                    cmd,
                    check=True,
                    env=env,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                )
            break  # success!
        except subprocess.CalledProcessError as e:
            if attempt < max_retries:
                log.warning("⚠ Scene '%s' failed (OOM suspected). Retrying with higher densify_grad_threshold...", scene_id)
                if "--densify_grad_threshold" in cmd:
                    idx = cmd.index("--densify_grad_threshold")
                    cmd[idx+1] = str(0.0003)  # Safer threshold for large scenes
                
                # Clean up the failed output directory
                import shutil
                model_path = output_root / scene_id
                if model_path.exists():
                    shutil.rmtree(model_path)
                    
                attempt += 1
            else:
                elapsed = timedelta(seconds=int(time.monotonic() - t0))
                log.error("✗ FAILED scene: '%s' after %s on GPU %s. Check log: %s", scene_id, elapsed, gpu_id, log_file)
                gpu_queue.put(gpu_id)
                return scene_id, False, str(e)
        except KeyboardInterrupt:
            gpu_queue.put(gpu_id)
            raise

    elapsed = timedelta(seconds=int(time.monotonic() - t0))
    log.info("✓ Finished training scene: '%s' in %s (GPU %s).", scene_id, elapsed, gpu_id)

    # Return GPU to the queue so the next scene can use it
    gpu_queue.put(gpu_id)
    return scene_id, True, str(log_file)


def is_already_trained(model_path: Path, iterations: int) -> bool:
    """Return True if a trained PLY already exists for this iteration."""
    ply = model_path / "point_cloud" / f"iteration_{iterations}" / "point_cloud.ply"
    return ply.is_file()


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Parallel 3D Gaussian Splatting training loop for AI Race 2026.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--gpus", type=str, default="0,1", help="Comma-separated list of GPU IDs to use (e.g. 0,1)")
    p.add_argument("--data-root", type=Path, default=DATA_ROOT, help="Root directory containing the set sub-directories.")
    p.add_argument("--sets", nargs="+", default=SET_DIRS, metavar="SET", help="Which set sub-directories to scan.")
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
    p.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS, help="Number of 3D-GS training iterations.")
    p.add_argument("--gs-train", type=Path, default=GS_TRAIN_SCRIPT, help="Path to the gaussian-splatting train.py script.")
    p.add_argument("--output-root", type=Path, default=OUTPUT_ROOT, help="Root directory for trained model outputs.")
    p.add_argument("--skip-existing", action="store_true", help="Skip already trained scenes.")
    p.add_argument("--dry-run", action="store_true", help="Print commands without executing them.")
    return p.parse_args()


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

    log.info("Starting Parallel Training Pipeline")
    if not args.gs_train.is_file() and not args.dry_run:
        log.error("train.py not found at '%s'. Did you run setup.sh first?", args.gs_train)
        sys.exit(1)

    all_scenes = find_scenes(args.data_root, args.sets)
    if not all_scenes:
        log.error("No valid scenes found under %s.", args.data_root)
        sys.exit(1)

    if args.scenes:
        requested = {s.lower() for s in args.scenes}
        all_scenes = [(sid, sp) for sid, sp in all_scenes if sid.lower() in requested]
        if not all_scenes:
            log.error("None of the requested scenes were found: %s", args.scenes)
            sys.exit(1)

    log.info("Found %d scene(s) to process.", len(all_scenes))
    args.output_root.mkdir(parents=True, exist_ok=True)

    python_exe = _get_python_executable()
    log.info("Using Python interpreter: %s", python_exe)

    # Setup GPU Queue
    gpu_list = [g.strip() for g in args.gpus.split(",")]
    gpu_queue = queue.Queue()
    for g in gpu_list:
        gpu_queue.put(g)
    
    log.info("Using GPUs: %s (Max parallel workers: %d)", gpu_list, len(gpu_list))

    pipeline_start = time.monotonic()
    
    succeeded = []
    failed = []
    skipped = []
    
    # We will submit all tasks to a thread pool with max_workers = number of GPUs
    tasks = []
    
    with ThreadPoolExecutor(max_workers=len(gpu_list)) as executor:
        for scene_id, scene_path in all_scenes:
            model_path = args.output_root / scene_id

            if args.skip_existing and is_already_trained(model_path, args.iterations):
                log.info("⏭  Scene '%s' already trained at iteration %d – skipping.", scene_id, args.iterations)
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
            )
            
            tasks.append(
                executor.submit(run_training_worker, scene_id, cmd, gpu_queue, args.output_root, args.iterations, python_exe, args.dry_run)
            )
            
        # Wait for all tasks to complete and gather results
        for future in as_completed(tasks):
            scene_id, ok, log_path = future.result()
            if ok:
                succeeded.append(scene_id)
            else:
                failed.append(scene_id)

    # ── Summary ───────────────────────────────────────────────────────────────
    total_time = timedelta(seconds=int(time.monotonic() - pipeline_start))
    log.info("=" * 60)
    log.info("Parallel Pipeline complete in %s.", total_time)
    log.info("  Succeeded : %d  %s", len(succeeded), succeeded)
    log.info("  Skipped   : %d  %s", len(skipped),   skipped)
    log.info("  Failed    : %d  %s", len(failed),     failed)

    if failed:
        log.error("Some scenes failed. Check their respective log files in %s", args.output_root)
        sys.exit(1)


if __name__ == "__main__":
    main()
