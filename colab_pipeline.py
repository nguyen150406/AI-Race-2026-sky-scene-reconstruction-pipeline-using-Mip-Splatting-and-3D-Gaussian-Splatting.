"""
colab_pipeline.py  –  AI Race 2026 | 3D Gaussian Splatting
============================================================
Run this file cell-by-cell on Google Colab (GPU runtime: T4 or better).
Each section marked  # %% CELL N  is one Colab cell.

Before you start
----------------
1. Runtime → Change runtime type → GPU (T4 is free; L4/A100 via Colab Pro)
2. Upload your data to Google Drive FIRST (see CELL 2 for the expected layout)
3. Copy this file plus the four pipeline scripts to Drive:
       train_pipeline.py
       render_test_poses.py
       pack_submission.py
       requirements.txt
   Drag-and-drop them into  MyDrive/AI_RACE_2026/  in the Drive UI.

Google Drive layout expected
-----------------------------
MyDrive/AI_RACE_2026/
  data/
    phase1/
      public_set/        ← scenes: hcm0031, HCM0181, ...
      private_set1/      ← scenes: HCM0249, HNI0131, ...
  train_pipeline.py
  render_test_poses.py
  pack_submission.py
  requirements.txt

Everything else (gaussian-splatting clone, output/, results/) is created
automatically and persisted to Drive so work survives session disconnects.

Estimated runtimes on T4
-------------------------
  CUDA extension build  :  8–12 min (one-time, cached to Drive)
  Training per scene    :  20–35 min @ 7k iters
  13 scenes × 7k iters  :  ~5–7 h total
  13 scenes × 30k iters :  ~24–36 h → split across multiple sessions using
                            --skip-existing flag (see CELL 5)
"""

# %% CELL 0 — Verify GPU runtime
# ─────────────────────────────────────────────────────────────────────────────
# Run this first. If no GPU is shown, go to:
#   Runtime → Change runtime type → Hardware accelerator → GPU (T4)
# ─────────────────────────────────────────────────────────────────────────────

import subprocess, sys, os, pathlib

result = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                         "--format=csv,noheader"], capture_output=True, text=True)
print("GPU info:", result.stdout.strip())

import torch
print(f"PyTorch : {torch.__version__}")
print(f"CUDA    : {torch.version.cuda}")
assert torch.cuda.is_available(), (
    "\n❌  No GPU detected!\n"
    "    Go to Runtime → Change runtime type → GPU (T4) and re-run."
)
print(f"\n✓  GPU ready: {torch.cuda.get_device_name(0)}")


# %% CELL 1 — Mount Google Drive and set project root
# ─────────────────────────────────────────────────────────────────────────────
# All files (code, data, outputs) live on Drive so nothing is lost on
# session disconnect.
# ─────────────────────────────────────────────────────────────────────────────

from google.colab import drive
drive.mount('/content/drive', force_remount=False)

PROJECT_ROOT = pathlib.Path("/content/drive/MyDrive/AI_RACE_2026")
PROJECT_ROOT.mkdir(parents=True, exist_ok=True)
os.chdir(PROJECT_ROOT)

print(f"✓  Working directory: {os.getcwd()}")
print("\nContents of project root:")
for p in sorted(PROJECT_ROOT.iterdir()):
    print(f"  {'📁' if p.is_dir() else '📄'} {p.name}")


# %% CELL 2 — (One-time) Upload data to Google Drive
# ─────────────────────────────────────────────────────────────────────────────
# OPTION A — Upload from local machine (slow for large datasets):
#     from google.colab import files
#     files.upload()           ← select data_phase1.zip
#     !unzip -q data_phase1.zip -d data/phase1/
#
# OPTION B — Upload via rclone from a server (recommended for large data):
#     Uncomment and configure the rclone block below.
#
# OPTION C — The data is already on Drive from a previous session:
#     Just verify the path exists and skip this cell.
# ─────────────────────────────────────────────────────────────────────────────

data_root = PROJECT_ROOT / "data" / "phase1"
if data_root.is_dir():
    scene_count = sum(
        1 for s in (data_root / "public_set").iterdir()   if s.is_dir()
        and not s.name.startswith(".")
    ) + sum(
        1 for s in (data_root / "private_set1").iterdir() if s.is_dir()
        and not s.name.startswith(".")
    )
    print(f"✓  Data already on Drive ({scene_count} scenes found). Skip upload.")
else:
    print("⚠️  Data not found. Choose an upload option from the comments above.")
    print(f"    Expected path: {data_root}")

# --- OPTION A: uncomment to upload a ZIP from your local PC ----------------
# from google.colab import files
# print("Select data_phase1.zip to upload:")
# uploaded = files.upload()
# zip_name = list(uploaded.keys())[0]
# !unzip -q "{zip_name}" -d data/
# print("Upload complete.")
# ---------------------------------------------------------------------------


# %% CELL 3 — Install system dependencies (one-time per session)
# ─────────────────────────────────────────────────────────────────────────────
# These apt packages are needed to compile the CUDA extensions.
# Colab resets the VM on each new session, so this cell always needs to run,
# but it finishes in < 30 s on a warm VM.
# ─────────────────────────────────────────────────────────────────────────────

print("Installing system packages ...")
subprocess.run(
    ["apt-get", "install", "-y", "-q",
     "libglm-dev", "libglew-dev", "libglfw3-dev",   # optional: SIBR viewer
     "cmake", "build-essential"],
    check=False, capture_output=True,
)
print("✓  System packages ready.")


# %% CELL 4 — Clone gaussian-splatting and build CUDA extensions
# ─────────────────────────────────────────────────────────────────────────────
# The repo is cloned to Drive so you don't re-clone each session.
# The CUDA extensions (diff-gaussian-rasterization, simple-knn) are compiled
# the first time and cached in Drive's site-packages mirror.
#
# ⚠️  CUDA architecture flags MUST match your GPU:
#     T4   → 7.5     V100 → 7.0    A10G → 8.6
#     L4   → 8.9     A100 → 8.0
#     Set TORCH_CUDA_ARCH_LIST to your GPU's compute capability below.
# ─────────────────────────────────────────────────────────────────────────────

import torch

# Auto-detect GPU compute capability
cc_major, cc_minor = torch.cuda.get_device_capability(0)
cuda_arch = f"{cc_major}.{cc_minor}"
print(f"GPU compute capability detected: {cuda_arch}")

# Set env vars for compilation
os.environ["TORCH_CUDA_ARCH_LIST"] = cuda_arch
os.environ["CUDA_HOME"] = "/usr/local/cuda"
os.environ["MAX_JOBS"] = "4"   # parallel compilation jobs (reduce if OOM)

# ── Clone the repo ────────────────────────────────────────────────────────────
GS_DIR = PROJECT_ROOT / "gaussian-splatting"

if not (GS_DIR / ".git").is_dir():
    print("Cloning gaussian-splatting (this may take 1–2 min) ...")
    subprocess.run(
        ["git", "clone", "--depth", "1",
         "https://github.com/graphdeco-inria/gaussian-splatting.git",
         str(GS_DIR)],
        check=True,
    )
    print("Updating submodules ...")
    subprocess.run(
        ["git", "-C", str(GS_DIR), "submodule", "update", "--init", "--recursive"],
        check=True,
    )
    print("✓  Repository cloned.")
else:
    print("✓  Repo already on Drive – skipping clone.")

# Add GS to Python path for all subsequent cells
if str(GS_DIR) not in sys.path:
    sys.path.insert(0, str(GS_DIR))
os.environ["PYTHONPATH"] = f"{GS_DIR}:{os.environ.get('PYTHONPATH', '')}"

# ── Install Python dependencies ───────────────────────────────────────────────
print("\nInstalling Python dependencies ...")
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"],
    check=True,
)
print("✓  Python dependencies installed.")

# ── Build diff-gaussian-rasterization ─────────────────────────────────────────
DGR_DIR = GS_DIR / "submodules" / "diff-gaussian-rasterization"
print(f"\nBuilding diff-gaussian-rasterization (compute {cuda_arch}) ...")
print("  This takes 5–10 min on first run. Grab a coffee ☕")
result = subprocess.run(
    [sys.executable, "-m", "pip", "install", str(DGR_DIR)],
    capture_output=True, text=True,
)
if result.returncode != 0:
    print("STDERR:", result.stderr[-3000:])   # show last 3k chars of errors
    raise RuntimeError("diff-gaussian-rasterization build FAILED. See errors above.")
print("✓  diff-gaussian-rasterization installed.")

# ── Build simple-knn ──────────────────────────────────────────────────────────
KNN_DIR = GS_DIR / "submodules" / "simple-knn"
print(f"\nBuilding simple-knn ...")
result = subprocess.run(
    [sys.executable, "-m", "pip", "install", str(KNN_DIR)],
    capture_output=True, text=True,
)
if result.returncode != 0:
    print("STDERR:", result.stderr[-3000:])
    raise RuntimeError("simple-knn build FAILED.")
print("✓  simple-knn installed.")

# ── Smoke test ──────────────────────────────────────────────────────────────────────────────────
print("\nRunning smoke tests ...")
import importlib
for mod in ["diff_gaussian_rasterization", "simple_knn"]:
    importlib.import_module(mod)
    print(f"  ✓  {mod}")
print("\n✅  All CUDA extensions ready!")


# %% CELL 4b — Diagnose common issues BEFORE training
# ──────────────────────────────────────────────────────────────────────────────────
# Run this once after Cell 4 to catch environment and data issues early.
# A clean run prints only ✓ lines. Any ❌  line identifies the root cause.
# ──────────────────────────────────────────────────────────────────────────────────

import importlib, pathlib, subprocess, sys

def check(label, ok, detail=""):
    icon = "✓ " if ok else "❌ "
    print(f"  {icon} {label}" + (f": {detail}" if detail else ""))

print("=" * 55)
print("DIAGNOSTIC REPORT")
print("=" * 55)

# ── 1. Python interpreter & packages ──────────────────────────────────────
print("\n[1] Python interpreter")
check("sys.executable", True, sys.executable)

for pkg in ["diff_gaussian_rasterization", "simple_knn",
            "torch", "plyfile", "pandas", "PIL"]:
    try:
        importlib.import_module(pkg)
        check(f"import {pkg}", True)
    except ImportError as e:
        check(f"import {pkg}", False, str(e))

# ── 2. Find the Python that owns the CUDA extensions ────────────────────────
print("\n[2] Python executable that owns CUDA extensions")
good_python = None
for candidate in [sys.executable,
                  "/usr/local/bin/python3",
                  "/opt/conda/bin/python3",
                  "/usr/bin/python3"]:
    if not pathlib.Path(candidate).exists():
        continue
    r = subprocess.run([candidate, "-c", "import diff_gaussian_rasterization"],
                       capture_output=True)
    ok = (r.returncode == 0)
    check(candidate, ok, "has extensions" if ok else "MISSING extensions")
    if ok and good_python is None:
        good_python = candidate

if good_python:
    print(f"  → Will use: {good_python}")
else:
    print("  ❌  No valid interpreter found — re-run Cell 4 to rebuild extensions!")

# ── 3. gaussian-splatting repo ───────────────────────────────────────────────
print("\n[3] gaussian-splatting repository")
GS = PROJECT_ROOT / "gaussian-splatting"
check("repo cloned",        (GS / ".git").exists())
check("train.py exists",    (GS / "train.py").exists())
check("diff-gaussian-rast", (GS / "submodules" / "diff-gaussian-rasterization").exists())
check("simple-knn",         (GS / "submodules" / "simple-knn").exists())
check("in sys.path",        str(GS) in sys.path)
check("in PYTHONPATH",      str(GS) in os.environ.get("PYTHONPATH", ""))

# ── 4. Data layout ─────────────────────────────────────────────────────────────────
print("\n[4] Data layout")
DATA = PROJECT_ROOT / "data" / "phase1"
for set_name in ["public_set", "private_set1"]:
    set_path = DATA / set_name
    if not set_path.exists():
        check(f"{set_name}/", False, "directory not found")
        continue
    scenes = [s for s in sorted(set_path.iterdir())
              if s.is_dir() and not s.name.startswith(".")]
    check(f"{set_name}/", True, f"{len(scenes)} scenes")
    for scene in scenes:
        has_imgs   = (scene / "train" / "images").is_dir()
        has_sparse = (scene / "train" / "sparse" / "0").is_dir()
        has_csv    = (scene / "test" / "test_poses.csv").is_file()
        issues = []
        if not has_imgs:   issues.append("MISSING train/images/")
        if not has_sparse: issues.append("MISSING train/sparse/0/")
        if not has_csv:    issues.append("MISSING test/test_poses.csv")
        check(f"  {scene.name}", not issues,
              "OK" if not issues else " | ".join(issues))

# ── 5. COLMAP camera model (must be SIMPLE_PINHOLE or PINHOLE) ────────────────
print("\n[5] COLMAP camera model check (3D-GS only supports SIMPLE_PINHOLE/PINHOLE)")
import struct

def read_cameras_model(cameras_bin_path):
    """Read the first camera model from a COLMAP cameras.bin."""
    MODEL_NAMES = {
        0: "SIMPLE_PINHOLE", 1: "PINHOLE",
        2: "SIMPLE_RADIAL",  3: "RADIAL",
        4: "OPENCV",         5: "OPENCV_FISHEYE",
        6: "FULL_OPENCV",    9: "THIN_PRISM_FISHEYE",
    }
    try:
        with open(cameras_bin_path, "rb") as f:
            num_cameras = struct.unpack("<Q", f.read(8))[0]
            if num_cameras == 0:
                return "EMPTY"
            _cam_id    = struct.unpack("<i", f.read(4))[0]
            model_id   = struct.unpack("<i", f.read(4))[0]
            return MODEL_NAMES.get(model_id, f"UNKNOWN({model_id})")
    except Exception as e:
        return f"READ_ERROR: {e}"

for set_name in ["public_set", "private_set1"]:
    set_path = DATA / set_name
    if not set_path.exists():
        continue
    for scene in sorted(set_path.iterdir()):
        if not scene.is_dir() or scene.name.startswith("."):
            continue
        cam_bin = scene / "train" / "sparse" / "0" / "cameras.bin"
        model   = read_cameras_model(cam_bin)
        supported = model in ("SIMPLE_PINHOLE", "PINHOLE")
        check(f"  {scene.name}: {model}", supported,
              "" if supported else "⚠️  3D-GS will FAIL with this model!")

print("\n" + "=" * 55)
print("Diagnostic complete.")
print("If all checks pass, proceed to Cell 5 (training).")
print("If [5] shows an unsupported camera model, see comments")
print("in Cell 5 for the --images_path workaround.")


# %% CELL 4c — Install COLMAP and undistort scenes  ← RUN THIS BEFORE CELL 5
# ─────────────────────────────────────────────────────────────────────────────
# ALL 13 scenes use SIMPLE_RADIAL cameras. 3D-GS will assert-fail instantly
# without this step.
#
# This cell is SELF-CONTAINED — it can be run independently without running
# Cell 5 first. It defines all variables it needs locally.
#
# What it does:
#   1. Installs COLMAP via apt-get (~30 s)
#   2. Runs undistort_scenes.py → colmap image_undistorter for every scene
#      (SIMPLE_RADIAL → PINHOLE)
#   3. Writes <scene>/train_undistorted/ to Drive (persistent across sessions)
#
# Time: ~2–4 min per scene × 13 scenes ≈ 30–50 min  (one-time only)
# ─────────────────────────────────────────────────────────────────────────────
import pathlib, shutil, subprocess, sys, os

# ── Resolve the correct Python interpreter (self-contained, no Cell 5 needed) ─
_4c_python = sys.executable
for _c in [sys.executable, "/usr/local/bin/python3",
           "/opt/conda/bin/python3", "/usr/bin/python3"]:
    if not pathlib.Path(_c).exists():
        continue
    if subprocess.run([_c, "-c", "import diff_gaussian_rasterization"],
                      capture_output=True).returncode == 0:
        _4c_python = _c
        break
print(f"Python interpreter : {_4c_python}")

# ── Build environment with PYTHONPATH ─────────────────────────────────────────
_4c_env = os.environ.copy()
_4c_gs  = str(PROJECT_ROOT / "gaussian-splatting")
_4c_pp  = [p for p in _4c_env.get("PYTHONPATH", "").split(":") if p]
if _4c_gs not in _4c_pp:
    _4c_pp.insert(0, _4c_gs)
_4c_env["PYTHONPATH"] = ":".join(_4c_pp)

# ── 1. Install COLMAP ─────────────────────────────────────────────────────────
print("\nInstalling COLMAP ...")
_apt = subprocess.run(
    ["apt-get", "install", "-y", "-q", "colmap"],
    capture_output=True, text=True,
)
if _apt.returncode != 0:
    print("apt-get stderr:", _apt.stderr[-1000:])
    raise RuntimeError("COLMAP apt-get install failed.")

colmap_exe = shutil.which("colmap")
if not colmap_exe:
    raise RuntimeError("colmap not found on PATH after installation.")

# COLMAP doesn't have a --version flag; use 'colmap help' and parse first line.
_ver = subprocess.run([colmap_exe, "help"], capture_output=True, text=True)
_ver_line = (_ver.stdout or _ver.stderr or "").splitlines()
_ver_str = next((l for l in _ver_line if "COLMAP" in l), "installed")
print(f"✓  COLMAP ready: {_ver_str.strip()}")

# ── 2. Run undistortion ───────────────────────────────────────────────────────
undistort_cmd = [
    _4c_python, "undistort_scenes.py",
    # "--scenes", "hcm0031",   # uncomment to process only specific scenes
    # "--force",                # uncomment to redo already-completed scenes
]
print(f"\nRunning: {' '.join(undistort_cmd)}")
print("This takes ~30–50 min for 13 scenes. Output is saved to Drive.\n")

_ud = subprocess.run(
    undistort_cmd,
    cwd=str(PROJECT_ROOT),
    env=_4c_env,
    stderr=subprocess.PIPE,
    stdout=None,    # stream progress live
    text=True,
)
if _ud.returncode != 0:
    print("\n❌  Undistortion FAILED. Last error output:")
    print(_ud.stderr[-3000:] or "(no stderr captured)")
    raise RuntimeError(
        "undistort_scenes.py failed. Fix errors above, then re-run this cell."
    )

print("\n✅  All scenes undistorted. train_undistorted/ dirs are on your Drive.")
print("    Proceed to Cell 5 to start training.")


# %% CELL 5 — Train all scenes
# ─────────────────────────────────────────────────────────────────────────────
# Adjust --iterations based on your time budget:
#   7000  → baseline (~20–35 min/scene × 13 = ~5–7 h)
#   30000 → production quality (~2–3 h/scene × 13 = multi-session)
#
# ✅  TIP: Use --skip-existing to resume across sessions safely.
#          Each session re-runs only scenes whose PLY isn't yet on Drive.
#
# ✅  TIP: Use --scenes to train specific scenes in this session:
#          e.g. run hcm0031 HCM0181 today, HCM0193 HCM0204 tomorrow.
# ─────────────────────────────────────────────────────────────────────────────
import os, sys, subprocess, pathlib

# ── Patch 3D-GS to ignore missing images in images.bin ────────────────────────
_readers_py = PROJECT_ROOT / "gaussian-splatting" / "scene" / "dataset_readers.py"
if _readers_py.exists():
    _code = _readers_py.read_text(encoding="utf-8")
    _target = "image_path = os.path.join(images_folder, extr.name)"
    _patch = _target + "\n        if not os.path.exists(image_path):\n            continue"
    if "if not os.path.exists(image_path):" not in _code:
        _code = _code.replace(_target, _patch)
        _readers_py.write_text(_code, encoding="utf-8")
        print("✓ Applied missing-image patch to dataset_readers.py")

ITERATIONS = 45000   # optimised for competition (thin telecom tower structures)

# Resolve the interpreter that actually owns diff_gaussian_rasterization.
# This is critical on Colab where sys.executable may point to the wrong Python.
_good_python = sys.executable
for _cand in [sys.executable, "/usr/local/bin/python3",
              "/opt/conda/bin/python3", "/usr/bin/python3"]:
    if not pathlib.Path(_cand).exists():
        continue
    _r = subprocess.run([_cand, "-c", "import diff_gaussian_rasterization"],
                        capture_output=True)
    if _r.returncode == 0:
        _good_python = _cand
        break
print(f"Using Python: {_good_python}")

# Build env with PYTHONPATH explicitly set so train.py subprocess inherits it.
_env = os.environ.copy()
_gs_dir = str(PROJECT_ROOT / "gaussian-splatting")
_existing_pp = _env.get("PYTHONPATH", "")
_parts = [p for p in _existing_pp.split(":") if p]
if _gs_dir not in _parts:
    _parts.insert(0, _gs_dir)
_env["PYTHONPATH"] = ":".join(_parts)

train_cmd = [
    _good_python, "train_pipeline.py",
    "--iterations", str(ITERATIONS),
    "--skip-existing",   # safe to re-run after disconnect
    # Optimised hyperparameters are now baked into train_pipeline.py defaults.
    # Override them here only if you need a different value for this run.
    # "--scenes", "hcm0031", "HCM0181",   # uncomment to train specific scenes
]
print(f"Running: {' '.join(train_cmd)}\n")

# Capture stderr so failures always show the root cause.
result = subprocess.run(
    train_cmd,
    cwd=str(PROJECT_ROOT),
    env=_env,
    stderr=subprocess.PIPE,   # capture stderr for error reporting
    stdout=None,               # let stdout (progress bars) stream live
    text=True,
)
if result.returncode != 0:
    print("\n" + "=" * 55)
    print("❌  TRAINING FAILED  —  last error output:")
    print("=" * 55)
    # Print the last 4000 chars of stderr so the Python traceback is visible
    stderr_tail = (result.stderr or "")[-4000:]
    print(stderr_tail if stderr_tail else "(no stderr captured)")
    print("\n💡 Common fixes:")
    print("   • ModuleNotFoundError: re-run Cell 4 to rebuild CUDA extensions")
    print("   • Unsupported camera model: check Cell 4b diagnostic output [5]")
    print("   • OOM / CUDA out of memory: reduce --images_per_step or use -r 2")
else:
    print("\n✅  Training complete.")


# %% CELL 6 — Render all test poses
# ─────────────────────────────────────────────────────────────────────────────
# Renders novel views for every pose in test_poses.csv using the
# trained Gaussian models.  Results go to  results/<scene_id>/
#
# Typically < 2 min per scene (all 50–61 poses rendered in one GPU pass each).
# ─────────────────────────────────────────────────────────────────────────────

render_cmd = [
    sys.executable, "render_test_poses.py",
    "--iteration", str(ITERATIONS),
    # "--white-bg",          # uncomment if your scenes have white backgrounds
    # "--scenes", "hcm0031", # uncomment to render specific scenes only
]
print(f"Running: {' '.join(render_cmd)}\n")
result = subprocess.run(render_cmd, cwd=str(PROJECT_ROOT))
if result.returncode != 0:
    print("\n⚠️  Rendering finished with errors. Check logs above.")
else:
    print("\n✅  All test poses rendered.")


# %% CELL 7 — Validate and package submission
# ─────────────────────────────────────────────────────────────────────────────
# Validates every rendered image (existence + pixel dimensions) then
# creates submission_round1.zip on your Drive.
#
# Download it from the Drive sidebar (📁 icon on the left in Colab) or
# use the files.download() helper below.
# ─────────────────────────────────────────────────────────────────────────────

pack_cmd = [
    sys.executable, "pack_submission.py",
    # "--skip-dim-check",   # uncomment if Pillow is slow (unlikely)
]
print(f"Running: {' '.join(pack_cmd)}\n")
result = subprocess.run(pack_cmd, cwd=str(PROJECT_ROOT))
if result.returncode != 0:
    print("\n❌  Packaging FAILED – do NOT submit this ZIP. Fix errors above first.")
else:
    print("\n✅  submission_round1.zip is ready on your Drive!")

    # ── Optional: download directly to your browser ───────────────────────────
    from google.colab import files
    zip_path = str(PROJECT_ROOT / "submission_round1.zip")
    print(f"Starting download of {zip_path} ...")
    files.download(zip_path)


# %% CELL 8 — (Optional) Quick sanity check — preview rendered images
# ─────────────────────────────────────────────────────────────────────────────
# Display the first rendered image from each scene as a visual check
# before submitting.
# ─────────────────────────────────────────────────────────────────────────────

import glob
from IPython.display import display, Image as IPyImage
import pandas as pd

RESULTS_ROOT = PROJECT_ROOT / "results"
DATA_ROOT    = PROJECT_ROOT / "data" / "phase1"
SET_DIRS     = ["public_set", "private_set1"]

for set_name in SET_DIRS:
    set_path = DATA_ROOT / set_name
    if not set_path.is_dir():
        continue
    for scene_dir in sorted(set_path.iterdir()):
        if not scene_dir.is_dir() or scene_dir.name.startswith("."):
            continue
        scene_id = scene_dir.name
        csv = scene_dir / "test" / "test_poses.csv"
        if not csv.is_file():
            continue
        df = pd.read_csv(csv)
        first_image = str(df.iloc[0]["image_name"])
        img_path = RESULTS_ROOT / scene_id / first_image
        if img_path.is_file():
            print(f"\n{'─'*50}")
            print(f"Scene: {scene_id}  →  {first_image}")
            display(IPyImage(filename=str(img_path), width=400))
        else:
            print(f"\n⚠️  Scene '{scene_id}': first image not found → {img_path}")


# %% CELL 9 — (Optional) Resume after session disconnect
# ─────────────────────────────────────────────────────────────────────────────
# If your Colab session disconnects mid-training, run cells 0–4 again to
# restore the environment (Drive data is safe), then use --skip-existing:
#
#   python train_pipeline.py --iterations 30000 --skip-existing
#
# It will skip all scenes that already have a point_cloud.ply at iteration
# 30000 and continue with the remaining ones.
#
# For rendering, just re-run CELL 6 — it overwrites cleanly.
# ─────────────────────────────────────────────────────────────────────────────

print("This cell is documentation only. No code to run here.")
print()
print("Session recovery checklist:")
print("  1. Runtime → Connect (if disconnected)")
print("  2. Run CELL 0  – verify GPU")
print("  3. Run CELL 1  – remount Drive + cd to project root")
print("  4. Run CELL 3  – re-install apt packages (CUDA ext stay on Drive)")
print("  5. Run CELL 4  – re-add GS to sys.path, re-pip install extensions")
print("       (extensions rebuild only if not cached; usually < 30 s)")
print("  6. Run CELL 5  – resume training with --skip-existing")
print("  7. Run CELL 6  – render (once all training is done)")
print("  8. Run CELL 7  – package and download")
