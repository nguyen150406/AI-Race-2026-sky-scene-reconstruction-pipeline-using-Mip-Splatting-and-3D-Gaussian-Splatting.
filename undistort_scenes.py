#!/usr/bin/env python3
"""
undistort_scenes.py  –  AI Race 2026 | Pre-processing Step 0
=============================================================
Converts COLMAP sparse models from SIMPLE_RADIAL (with radial distortion)
to PINHOLE (undistorted) so that 3D Gaussian Splatting can load them.

WHY THIS IS NEEDED
------------------
3D-GS's COLMAP loader (scene/dataset_readers.py) asserts:
    assert intr.model in ("SIMPLE_PINHOLE", "PINHOLE"), \
        "Colmap camera model not handled: only undistorted datasets supported!"

All 13 competition scenes use SIMPLE_RADIAL. This script uses COLMAP's
built-in `image_undistorter` to:
  1. Remap each image through the inverse radial distortion map.
  2. Recompute the sparse model with a PINHOLE camera.
  3. Write the result to  <scene>/train_undistorted/  so the original data
     is never modified.

OUTPUT STRUCTURE (per scene)
-----------------------------
  <scene>/train_undistorted/
    images/       ← undistorted RGB frames (same filenames as original)
    sparse/
      0/
        cameras.bin   ← PINHOLE camera model  ← 3D-GS reads this
        images.bin
        points3D.bin

train_pipeline.py automatically prefers  train_undistorted/  over  train/
when both exist.

USAGE
-----
    # Undistort all scenes:
    python undistort_scenes.py

    # Specific scenes only:
    python undistort_scenes.py --scenes hcm0031 HCM0181

    # Check what COLMAP model each scene uses (no conversion):
    python undistort_scenes.py --check-only

PREREQUISITES
-------------
    COLMAP must be installed and on PATH:
        Linux / WSL / Colab:  sudo apt-get install -y colmap
        Conda:                conda install -c conda-forge colmap
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import struct
import subprocess
import sys
from pathlib import Path

# ── Configuration ─────────────────────────────────────────────────────────────

DATA_ROOT = Path("data/phase1")
SET_DIRS  = ["public_set", "private_set1"]

# Maximum image dimension allowed during undistortion.
# Set to the actual image width/height so COLMAP never downsizes further.
MAX_IMAGE_SIZE = 2000

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Camera-model helpers ──────────────────────────────────────────────────────

_MODEL_NAMES = {
    0: "SIMPLE_PINHOLE",
    1: "PINHOLE",
    2: "SIMPLE_RADIAL",
    3: "RADIAL",
    4: "OPENCV",
    5: "OPENCV_FISHEYE",
    6: "FULL_OPENCV",
    9: "THIN_PRISM_FISHEYE",
}

_SUPPORTED_MODELS = {"SIMPLE_PINHOLE", "PINHOLE"}
LOSSLESS_MARKER = ".lossless_images.json"


def read_first_camera_model(cameras_bin: Path) -> str:
    """Return the camera model name from the first entry in cameras.bin."""
    try:
        with open(cameras_bin, "rb") as f:
            num_cameras = struct.unpack("<Q", f.read(8))[0]
            if num_cameras == 0:
                return "EMPTY"
            f.read(4)  # camera_id (int32)
            model_id = struct.unpack("<i", f.read(4))[0]
            return _MODEL_NAMES.get(model_id, f"UNKNOWN({model_id})")
    except Exception as exc:
        return f"READ_ERROR: {exc}"


def needs_undistortion(cameras_bin: Path) -> bool:
    model = read_first_camera_model(cameras_bin)
    return model not in _SUPPORTED_MODELS


def read_colmap_image_names(images_bin: Path) -> list[str]:
    """Read image paths from COLMAP's binary model without third-party code."""
    names: list[str] = []
    with images_bin.open("rb") as handle:
        num_images = struct.unpack("<Q", handle.read(8))[0]
        for _ in range(num_images):
            handle.read(64)  # image id, qvec, tvec, camera id
            name = bytearray()
            while True:
                byte = handle.read(1)
                if not byte:
                    raise ValueError(f"Unexpected EOF while reading {images_bin}.")
                if byte == b"\x00":
                    break
                name.extend(byte)
            names.append(name.decode("utf-8"))
            num_points = struct.unpack("<Q", handle.read(8))[0]
            handle.seek(num_points * 24, 1)
    return names


def _link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        target.unlink()
    try:
        target.hardlink_to(source)
    except OSError:
        shutil.copy2(source, target)


def preserve_lossless_images(images_dir: Path, images_bin: Path) -> int:
    """Keep COLMAP PNGs and expose them under the paths in images.bin.

    Pillow identifies image type from file bytes, not the extension. A hard-link
    named ``frame.JPG`` can therefore contain the lossless PNG COLMAP wrote,
    while 3DGS still finds the exact file path stored in ``images.bin``.
    """
    expected_names = read_colmap_image_names(images_bin)
    all_files = [path for path in images_dir.rglob("*") if path.is_file()]
    exact = {path.relative_to(images_dir).as_posix().lower(): path for path in all_files}
    by_stem: dict[str, list[Path]] = {}
    for path in all_files:
        by_stem.setdefault(path.stem.lower(), []).append(path)

    linked = 0
    missing: list[str] = []
    for image_name in expected_names:
        relative = Path(*image_name.replace("\\", "/").split("/"))
        target = images_dir / relative
        source = exact.get(relative.as_posix().lower())
        candidates = by_stem.get(relative.stem.lower(), [])
        png_candidates = [path for path in candidates if path.suffix.lower() == ".png"]
        # Prefer PNG even when COLMAP also left a JPEG with the expected name.
        # The latter may be stale output from an older pipeline run.
        if len(png_candidates) == 1:
            source = png_candidates[0]
        elif source is None and len(candidates) == 1:
            source = candidates[0]
        if source is None:
            missing.append(image_name)
            continue
        if source.resolve() != target.resolve():
            _link_or_copy(source, target)
            linked += 1

    if missing:
        preview = ", ".join(missing[:5])
        log.warning(
            f"{len(missing)} image(s) from {images_bin} have no lossless source. First: {preview}. Bypassing."
        )
    return linked


def write_lossless_marker(out_root: Path, linked_count: int) -> None:
    (out_root / LOSSLESS_MARKER).write_text(
        json.dumps({"image_format": "COLMAP PNG retained", "linked_paths": linked_count}, indent=2),
        encoding="utf-8",
    )


# ── COLMAP check ──────────────────────────────────────────────────────────────

def check_colmap() -> str:
    """Return the path to colmap if found, else exit."""
    colmap = shutil.which("colmap")
    if colmap:
        log.info("Found COLMAP: %s", colmap)
        return colmap
    log.error(
        "COLMAP not found on PATH.\n"
        "  Install: sudo apt-get install -y colmap\n"
        "  Then re-run this script."
    )
    sys.exit(1)


# ── Per-scene undistortion ────────────────────────────────────────────────────

def undistort_scene(
    scene_id: str,
    scene_path: Path,
    colmap_exe: str,
    force: bool = False,
) -> bool:
    """
    Run COLMAP image_undistorter for one scene.

    Parameters
    ----------
    scene_id   : e.g. 'hcm0031'
    scene_path : absolute path to the scene root
    colmap_exe : path to the colmap binary
    force      : re-undistort even if output already exists

    Returns
    -------
    True on success, False on failure.
    """
    images_dir  = scene_path / "train" / "images"
    sparse_dir  = scene_path / "train" / "sparse" / "0"
    cameras_bin = sparse_dir / "cameras.bin"
    out_root    = scene_path / "train_undistorted"

    # ── Validate inputs ───────────────────────────────────────────────────────
    if not images_dir.is_dir():
        log.error("Scene '%s': images dir not found: %s", scene_id, images_dir)
        return False
    if not sparse_dir.is_dir():
        log.error("Scene '%s': sparse dir not found: %s", scene_id, sparse_dir)
        return False

    model = read_first_camera_model(cameras_bin)
    log.info("Scene '%s': camera model = %s", scene_id, model)

    if model in _SUPPORTED_MODELS:
        log.info("  → Already supported. No undistortion needed.")
        # Create a symlink-like structure so train_pipeline.py still finds it.
        _create_passthrough_undistorted(scene_path, out_root, images_dir, sparse_dir)
        return True

    # ── Check if already done ─────────────────────────────────────────────────
    done_marker = out_root / "sparse" / "0" / "cameras.bin"
    lossless_marker = out_root / LOSSLESS_MARKER
    if done_marker.is_file() and lossless_marker.is_file() and not force:
        result_model = read_first_camera_model(done_marker)
        if result_model in _SUPPORTED_MODELS:
            log.info(
                "  → train_undistorted/ already exists (%s). Skipping.",
                result_model,
            )
            return True
    elif done_marker.is_file() and not force:
        log.info("  → Existing output predates lossless-image handling; regenerating it.")

    # ── Run COLMAP image_undistorter ──────────────────────────────────────────
    # We write to a temp directory first, then restructure.
    tmp_out = scene_path / "_undistort_tmp"
    if tmp_out.exists():
        shutil.rmtree(tmp_out)
    tmp_out.mkdir(parents=True, exist_ok=True)

    cmd = [
        colmap_exe, "image_undistorter",
        "--image_path",     str(images_dir),
        "--input_path",     str(sparse_dir),
        "--output_path",    str(tmp_out),
        "--output_type",    "COLMAP",
        "--max_image_size", str(MAX_IMAGE_SIZE),
    ]
    log.info("  Running: %s", " ".join(cmd))

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        log.error(
            "  COLMAP failed for scene '%s' (return code %d):\n%s",
            scene_id, result.returncode, result.stderr[-3000:],
        )
        shutil.rmtree(tmp_out, ignore_errors=True)
        return False

    # ── Verify COLMAP produced PINHOLE output ─────────────────────────────────
    tmp_sparse = tmp_out / "sparse"
    if not tmp_sparse.is_dir():
        log.error("  COLMAP did not create sparse/ under %s.", tmp_out)
        shutil.rmtree(tmp_out, ignore_errors=True)
        return False

    out_model = read_first_camera_model(tmp_sparse / "cameras.bin")
    if out_model not in _SUPPORTED_MODELS:
        log.error(
            "  COLMAP output model is '%s' (expected PINHOLE). Cannot continue.",
            out_model,
        )
        shutil.rmtree(tmp_out, ignore_errors=True)
        return False

    log.info("  COLMAP output model: %s  ✓", out_model)

    # ── Restructure:  sparse/  →  sparse/0/  (required by 3D-GS) ─────────────
    #   COLMAP image_undistorter writes  sparse/cameras.bin  directly.
    #   3D-GS reads from                sparse/0/cameras.bin.
    tmp_sparse_0 = tmp_sparse / "0"
    tmp_sparse_0.mkdir(parents=True, exist_ok=True)
    for f in tmp_sparse.glob("*.bin"):
        f.rename(tmp_sparse_0 / f.name)
    log.info("  Moved sparse/*.bin → sparse/0/")

    # ── Preserve lossless image pixels ─────────────────────────────────────────
    # COLMAP writes PNGs but images.bin can still refer to the source .JPG
    # names. Link the PNG bytes under those expected paths; do not JPEG-encode.
    tmp_images = tmp_out / "images"
    linked_count = preserve_lossless_images(tmp_images, tmp_sparse_0 / "images.bin")
    log.info("  Retained COLMAP PNGs; linked %d COLMAP image path(s) without JPEG encoding.", linked_count)

    # ── Move to final location ─────────────────────────────────────────────────
    if out_root.exists():
        shutil.rmtree(out_root)
    tmp_out.rename(out_root)
    write_lossless_marker(out_root, linked_count)
    log.info("  Output written to: %s", out_root)
    return True


def _create_passthrough_undistorted(
    scene_path: Path,
    out_root: Path,
    images_dir: Path,
    sparse_dir: Path,
) -> None:
    """
    For scenes already using SIMPLE_PINHOLE/PINHOLE, create train_undistorted/
    with symlinks pointing at the original data so train_pipeline.py logic
    is uniform across all scenes.
    """
    if out_root.exists():
        return  # already created

    out_images = out_root / "images"
    out_sparse0 = out_root / "sparse" / "0"
    out_images.mkdir(parents=True, exist_ok=True)
    out_sparse0.mkdir(parents=True, exist_ok=True)

    # Symlink each image
    for img in images_dir.iterdir():
        link = out_images / img.name
        if not link.exists():
            link.symlink_to(img.resolve())

    # Symlink each .bin file
    for bin_file in sparse_dir.glob("*.bin"):
        link = out_sparse0 / bin_file.name
        if not link.exists():
            link.symlink_to(bin_file.resolve())

    write_lossless_marker(out_root, linked_count=0)
    log.info("  Created symlink passthrough at %s", out_root)


# ── Scene discovery ───────────────────────────────────────────────────────────

def find_scenes(data_root: Path, set_dirs: list[str]) -> list[tuple[str, Path]]:
    scenes: list[tuple[str, Path]] = []
    for set_name in set_dirs:
        set_path = data_root / set_name
        if not set_path.is_dir():
            log.warning("Set directory not found: %s", set_path)
            continue
        for candidate in sorted(set_path.iterdir()):
            if not candidate.is_dir() or candidate.name.startswith("."):
                continue
            if (candidate / "train" / "sparse" / "0").is_dir():
                scenes.append((candidate.name, candidate))
    return scenes


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Undistort COLMAP scenes for 3D Gaussian Splatting.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--sets",      nargs="+", default=SET_DIRS, metavar="SET")
    p.add_argument("--scenes",    nargs="+", default=None, metavar="SCENE_ID",
                   help="Process only these scene IDs.")
    p.add_argument("--force",     action="store_true",
                   help="Re-undistort even if output already exists.")
    p.add_argument("--check-only", action="store_true",
                   help="Print camera models only; do not undistort.")
    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    if not args.check_only:
        colmap_exe = check_colmap()

    all_scenes = find_scenes(args.data_root, args.sets)
    if not all_scenes:
        log.error("No scenes found under %s.", args.data_root)
        sys.exit(1)

    if args.scenes:
        requested = {s.lower() for s in args.scenes}
        all_scenes = [(sid, sp) for sid, sp in all_scenes if sid.lower() in requested]

    if args.check_only:
        log.info("Camera model check:")
        for scene_id, scene_path in all_scenes:
            cb = scene_path / "train" / "sparse" / "0" / "cameras.bin"
            model = read_first_camera_model(cb)
            flag = "✓ " if model in _SUPPORTED_MODELS else "❌"
            log.info("  %s %-14s  %s", flag, scene_id, model)
        return

    succeeded, failed = [], []
    for scene_id, scene_path in all_scenes:
        log.info("━" * 52)
        ok = undistort_scene(scene_id, scene_path, colmap_exe, force=args.force)
        (succeeded if ok else failed).append(scene_id)

    log.info("━" * 52)
    log.info("Done.  Succeeded: %d  |  Failed: %d", len(succeeded), len(failed))
    if failed:
        log.error("Failed scenes: %s", failed)
        sys.exit(1)
    log.info("Next: python train_pipeline.py")


if __name__ == "__main__":
    main()
