#!/usr/bin/env python3
"""
pack_submission.py  –  AI Race 2026 | 3D Gaussian Splatting
============================================================
Validates and packages the rendered results directory into
submission_round1.zip with the exact structure required by the
competition grading system.

Required output structure inside the ZIP
-----------------------------------------
    <scene_id>/<image_name>

    e.g.
        hcm0031/DJI_20241227155343_0023_V.JPG
        HCM0181/DJI_20241227155405_0001_V.JPG
        ...

Validation performed before zipping
-------------------------------------
  1. Every scene in data/ that has a test_poses.csv must have a
     corresponding results/<scene_id>/ directory.
  2. Every image_name row in each test_poses.csv must have a matching
     rendered file in results/<scene_id>/.
  3. Each rendered image must be readable and its pixel dimensions
     must EXACTLY match the (width, height) specified in the CSV row.

If any check fails the script exits with a non-zero status and a
clear error message – it will NOT produce a broken ZIP.

Usage
-----
    # Validate + package everything:
    python pack_submission.py

    # Skip the image-dimension check (faster, use only if pressed for time):
    python pack_submission.py --skip-dim-check

    # Override output zip name:
    python pack_submission.py --output my_submission.zip

    # Only validate, do not create ZIP:
    python pack_submission.py --validate-only
"""

from __future__ import annotations

import argparse
import logging
import sys
import zipfile
from pathlib import Path

import pandas as pd

# Pillow is only needed for the optional dimension check
try:
    from PIL import Image as PILImage
    _PIL_AVAILABLE = True
except ImportError:
    _PIL_AVAILABLE = False
    
# ── Configuration ─────────────────────────────────────────────────────────────

DATA_ROOT    = Path("data/phase1")
SET_DIRS     = ["private_set1"]
RESULTS_ROOT = Path("results")
OUTPUT_ZIP   = Path("submission_round1.zip")

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Helpers ───────────────────────────────────────────────────────────────────

def find_scenes(data_root: Path, set_dirs: list[str]) -> list[tuple[str, Path]]:
    """Return sorted (scene_id, scene_path) pairs that have a test_poses.csv."""
    scenes: list[tuple[str, Path]] = []
    for set_name in set_dirs:
        set_path = data_root / set_name
        if not set_path.is_dir():
            log.warning("Set directory not found: %s – skipping.", set_path)
            continue
        for candidate in sorted(set_path.iterdir()):
            if not candidate.is_dir() or candidate.name.startswith("."):
                continue
            csv = candidate / "test" / "test_poses.csv"
            if csv.is_file():
                scenes.append((candidate.name, candidate))
    return scenes


def validate_scene(
    scene_id: str,
    scene_path: Path,
    results_root: Path,
    check_dims: bool,
) -> list[tuple[Path, str]]:
    """
    Validate one scene and return a list of (absolute_path, zip_arcname) pairs
    for every image that passes validation.

    Raises SystemExit on a fatal error (missing directory, missing file, or
    dimension mismatch) so the caller never creates a broken ZIP.

    Parameters
    ----------
    scene_id      : folder name of the scene (e.g. 'hcm0031')
    scene_path    : absolute path to the scene root
    results_root  : root of the rendered output (e.g. Path('results'))
    check_dims    : if True, open each image and verify pixel dimensions

    Returns
    -------
    List of (src_path, arcname) tuples ready to be added to the ZIP.
    """
    csv_path    = scene_path / "test" / "test_poses.csv"
    results_dir = results_root / scene_id

    # ── 1. Results directory must exist ───────────────────────────────────────
    if not results_dir.is_dir():
        log.error(
            "[FAIL] Scene '%s': results directory not found → %s\n"
            "       Run render_test_poses.py first.",
            scene_id, results_dir,
        )
        sys.exit(1)

    # ── 2. Parse test_poses.csv ───────────────────────────────────────────────
    df = pd.read_csv(csv_path)
    n_poses = len(df)

    entries: list[tuple[Path, str]] = []
    errors:  list[str]              = []

    for _, row in df.iterrows():
        image_name = str(row.image_name)
        src_path   = results_dir / image_name
        arcname    = f"{scene_id}/{image_name}"   # path inside the ZIP

        # ── 3. Rendered file must exist ───────────────────────────────────────
        if not src_path.is_file():
            errors.append(f"  MISSING file: {src_path}")
            continue

        # ── 4. Pixel dimensions must match CSV exactly ────────────────────────
        if check_dims:
            if not _PIL_AVAILABLE:
                log.warning("Pillow not installed – skipping dimension checks.")
            else:
                try:
                    with PILImage.open(str(src_path)) as img:
                        actual_w, actual_h = img.size
                    req_w, req_h = int(row.width), int(row.height)
                    if actual_w != req_w or actual_h != req_h:
                        errors.append(
                            f"  DIM MISMATCH: {src_path.name}  "
                            f"got ({actual_w}×{actual_h}), "
                            f"expected ({req_w}×{req_h})"
                        )
                        continue
                except Exception as exc:
                    errors.append(
                        f"  UNREADABLE: {src_path.name} → {exc}"
                    )
                    continue

        entries.append((src_path, arcname))

    # ── Report errors and abort if any ───────────────────────────────────────
    if errors:
        log.error(
            "[FAIL] Scene '%s' has %d error(s) out of %d poses:\n%s",
            scene_id, len(errors), n_poses, "\n".join(errors),
        )
        sys.exit(1)

    log.info(
        "[OK]   Scene '%-12s'  %d / %d images validated.",
        scene_id, len(entries), n_poses,
    )
    return entries


def build_zip(
    entries: list[tuple[Path, str]],
    output_path: Path,
) -> None:
    """Write all validated entries into a ZIP at *output_path*."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    log.info("Writing %s ...", output_path)
    with zipfile.ZipFile(
        str(output_path),
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,          # balanced speed / size
    ) as zf:
        for src_path, arcname in entries:
            zf.write(str(src_path), arcname)
            log.debug("  + %s", arcname)

    size_mb = output_path.stat().st_size / 1_048_576
    log.info("ZIP created: %s  (%.1f MB,  %d files)", output_path, size_mb, len(entries))


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Validate and package rendered results into submission_round1.zip.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-root",    type=Path, default=DATA_ROOT,
                   help="Root directory containing the competition sets.")
    p.add_argument("--sets",         nargs="+", default=SET_DIRS, metavar="SET",
                   help="Which set sub-directories to include.")
    p.add_argument("--results-root", type=Path, default=RESULTS_ROOT,
                   help="Root directory of rendered images (output of render_test_poses.py).")
    p.add_argument("--output",       type=Path, default=OUTPUT_ZIP,
                   help="Output ZIP filename.")
    p.add_argument("--skip-dim-check", action="store_true",
                   help="Skip pixel-dimension validation (faster).")
    p.add_argument("--validate-only",  action="store_true",
                   help="Only validate; do not create the ZIP.")
    p.add_argument("--scenes",       nargs="+", default=None, metavar="SCENE_ID",
                   help="Package only these scene IDs (default: all).")
    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    # ── Discover scenes ───────────────────────────────────────────────────────
    all_scenes = find_scenes(args.data_root, args.sets)
    if not all_scenes:
        log.error("No scenes with test_poses.csv found under %s.", args.data_root)
        sys.exit(1)

    if args.scenes:
        requested = {s.lower() for s in args.scenes}
        all_scenes = [(sid, sp) for sid, sp in all_scenes if sid.lower() in requested]
        if not all_scenes:
            log.error("None of the requested scenes were found: %s", args.scenes)
            sys.exit(1)

    check_dims = (not args.skip_dim_check)
    if check_dims and not _PIL_AVAILABLE:
        log.warning("Pillow is not installed – dimension checks will be skipped.")
        check_dims = False

    log.info("=" * 60)
    log.info("Validating %d scene(s)  (dim_check=%s):", len(all_scenes), check_dims)

    # ── Validate all scenes, collecting (src, arcname) pairs ─────────────────
    all_entries: list[tuple[Path, str]] = []

    for scene_id, scene_path in all_scenes:
        entries = validate_scene(
            scene_id    = scene_id,
            scene_path  = scene_path,
            results_root = args.results_root,
            check_dims   = check_dims,
        )
        all_entries.extend(entries)

    # ── Summary ───────────────────────────────────────────────────────────────
    log.info("=" * 60)
    log.info(
        "Validation PASSED  –  %d total images across %d scene(s).",
        len(all_entries), len(all_scenes),
    )

    # ── ZIP ───────────────────────────────────────────────────────────────────
    if args.validate_only:
        log.info("--validate-only: ZIP not created.")
        return

    build_zip(all_entries, args.output)

    # ── Final structure preview ───────────────────────────────────────────────
    log.info("")
    log.info("ZIP internal structure (first 6 entries):")
    with zipfile.ZipFile(str(args.output), "r") as zf:
        names = zf.namelist()
    for name in names[:6]:
        log.info("  %s", name)
    if len(names) > 6:
        log.info("  ... and %d more files.", len(names) - 6)

    log.info("")
    log.info("━" * 60)
    log.info(" ✓  %s is ready for submission!", args.output)
    log.info("━" * 60)


if __name__ == "__main__":
    main()
