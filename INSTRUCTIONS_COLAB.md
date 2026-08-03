# 🌐 Training Specific Scenes on Google Colab

> **Use this guide** when you want to train a small batch of scenes (1–4) using
> Google Colab's free or Pro GPU. For full 13-scene training, use the
> **Server Instructions** instead.

---

## Prerequisites

| Item | Details |
|------|---------|
| **Colab tier** | Free (T4) works but disconnects after ~90 min idle. Colab Pro (L4/A100) recommended. |
| **Google Drive space** | ~15 GB free (data + models + renders) |
| **Data uploaded** | Competition data already on Google Drive |

---

## Step 0 — Upload Data to Google Drive

Before anything else, your Google Drive must have this structure:

```
MyDrive/AI_RACE_2026/
├── data/
│   └── phase1/
│       ├── public_set/        ← hcm0031, HCM0181, HCM0193, HCM0204, hcm0034
│       └── private_set1/      ← HCM0249, HCM0254, HCM0276, HCM1439, HNI0131, HNI0265, HNI0366, HNI0437
├── train_pipeline.py
├── train_parallel.py
├── render_test_poses.py
├── pack_submission.py
├── undistort_scenes.py
├── colab_pipeline.py
├── requirements.txt
└── setup.sh
```

**Upload options:**
- **Drag & drop** the files into Google Drive web UI
- **Or** zip everything and upload, then unzip in Colab

---

## Step 1 — Open Colab & Select GPU

1. Go to [Google Colab](https://colab.research.google.com/)
2. Create a **New Notebook**
3. **Runtime → Change runtime type → GPU (T4)** (or L4/A100 if Pro)
4. Verify GPU:

```python
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
import torch
print(f"PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}")
assert torch.cuda.is_available(), "No GPU!"
print(f"✓ GPU ready: {torch.cuda.get_device_name(0)}")
```

---

## Step 2 — Mount Drive & Set Working Directory

```python
from google.colab import drive
import os, pathlib

drive.mount('/content/drive', force_remount=False)

PROJECT_ROOT = pathlib.Path("/content/drive/MyDrive/AI_RACE_2026")
os.chdir(PROJECT_ROOT)
print(f"✓ Working directory: {os.getcwd()}")
```

---

## Step 3 — Install System Packages

```python
import subprocess
subprocess.run(["apt-get", "install", "-y", "-q",
    "libglm-dev", "cmake", "build-essential", "colmap"],
    check=False, capture_output=True)
print("✓ System packages installed")
```

---

## Step 4 — Clone Gaussian Splatting & Build CUDA Extensions

```python
import torch, subprocess, sys, os, pathlib

# Auto-detect GPU compute capability
cc_major, cc_minor = torch.cuda.get_device_capability(0)
cuda_arch = f"{cc_major}.{cc_minor}"
os.environ["TORCH_CUDA_ARCH_LIST"] = cuda_arch
os.environ["CUDA_HOME"] = "/usr/local/cuda"
os.environ["MAX_JOBS"] = "4"

GS_DIR = PROJECT_ROOT / "gaussian-splatting"

# Clone if not already present
if not (GS_DIR / ".git").is_dir():
    print("Cloning gaussian-splatting ...")
    subprocess.run(["git", "clone", "--depth", "1",
        "https://github.com/graphdeco-inria/gaussian-splatting.git",
        str(GS_DIR)], check=True)
    subprocess.run(["git", "-C", str(GS_DIR), "submodule", "update",
        "--init", "--recursive"], check=True)
    print("✓ Cloned")
else:
    print("✓ Already cloned")

# Add to Python path
if str(GS_DIR) not in sys.path:
    sys.path.insert(0, str(GS_DIR))
os.environ["PYTHONPATH"] = f"{GS_DIR}:{os.environ.get('PYTHONPATH', '')}"

# Install Python deps
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)

# Build CUDA extensions
print("\nBuilding diff-gaussian-rasterization (5-10 min first time) ...")
subprocess.run([sys.executable, "-m", "pip", "install",
    str(GS_DIR / "submodules" / "diff-gaussian-rasterization")], check=True, capture_output=True)
print("✓ diff-gaussian-rasterization")

print("Building simple-knn ...")
subprocess.run([sys.executable, "-m", "pip", "install",
    str(GS_DIR / "submodules" / "simple-knn")], check=True, capture_output=True)
print("✓ simple-knn")

# Smoke test
import importlib
for mod in ["diff_gaussian_rasterization", "simple_knn"]:
    importlib.import_module(mod)
    print(f"  ✓ {mod}")
print("\n✅ All CUDA extensions ready!")
```

---

## Step 5 — Undistort Scenes (One-Time Only)

> **Why?** All 13 scenes use SIMPLE_RADIAL cameras. 3D-GS only supports
> PINHOLE. This step converts them.

```python
import subprocess, sys, os

# Find correct Python
python_exe = sys.executable
env = os.environ.copy()
env["PYTHONPATH"] = f"{GS_DIR}:{env.get('PYTHONPATH', '')}"

# Undistort specific scenes only (saves time)
# Change this list to the scenes you want to train
SCENES_TO_TRAIN = ["hcm0031", "HCM0181"]

undistort_cmd = [python_exe, "undistort_scenes.py", "--scenes"] + SCENES_TO_TRAIN
print(f"Running: {' '.join(undistort_cmd)}")
result = subprocess.run(undistort_cmd, cwd=str(PROJECT_ROOT), env=env)
if result.returncode != 0:
    raise RuntimeError("Undistortion failed!")
print("✅ Undistortion complete")
```

> ⏱️ **Time:** ~2–4 min per scene. Only runs once — results are saved to Drive.

---

## Step 6 — Train Specific Scenes

```python
import subprocess, sys, os

SCENES_TO_TRAIN = ["hcm0031", "HCM0181"]   # ← CHANGE THIS
ITERATIONS = 45000                          # optimised setting

python_exe = sys.executable
env = os.environ.copy()
env["PYTHONPATH"] = f"{GS_DIR}:{env.get('PYTHONPATH', '')}"

# Patch missing-image safety net
_readers_py = PROJECT_ROOT / "gaussian-splatting" / "scene" / "dataset_readers.py"
if _readers_py.exists():
    _code = _readers_py.read_text(encoding="utf-8")
    _target = "image_path = os.path.join(images_folder, extr.name)"
    _patch = _target + "\n        if not os.path.exists(image_path):\n            continue"
    if "if not os.path.exists(image_path):" not in _code:
        _code = _code.replace(_target, _patch)
        _readers_py.write_text(_code, encoding="utf-8")
        print("✓ Applied missing-image patch")

train_cmd = [
    python_exe, "train_pipeline.py",
    "--iterations", str(ITERATIONS),
    "--skip-existing",
    "--scenes", *SCENES_TO_TRAIN,
]
print(f"Running: {' '.join(train_cmd)}\n")

result = subprocess.run(train_cmd, cwd=str(PROJECT_ROOT), env=env,
                        stdout=None, stderr=subprocess.PIPE, text=True)
if result.returncode != 0:
    print("❌ TRAINING FAILED")
    print(result.stderr[-3000:] if result.stderr else "(no stderr)")
else:
    print("\n✅ Training complete!")
```

> ⏱️ **Time per scene at 45k iterations:**
> - **T4:** ~60–90 min
> - **L4:** ~30–45 min
> - **A100:** ~15–25 min

> 💡 **Session disconnect?** Re-run Steps 1–4 to restore environment, then
> re-run Step 6 with `--skip-existing`. It will skip already-completed scenes.

---

## Step 7 — Render Test Poses

```python
SCENES_TO_TRAIN = ["hcm0031", "HCM0181"]   # ← same list as above

render_cmd = [
    sys.executable, "render_test_poses.py",
    "--iteration", str(ITERATIONS),
    "--scenes", *SCENES_TO_TRAIN,
    # "--no-supersample",   # uncomment if you get OOM errors
]
print(f"Running: {' '.join(render_cmd)}\n")
result = subprocess.run(render_cmd, cwd=str(PROJECT_ROOT))
if result.returncode != 0:
    print("⚠️ Rendering had errors")
else:
    print("✅ All test poses rendered")
```

> ⏱️ **Time:** ~1–2 min per scene (all poses rendered in one GPU pass each).

---

## Step 8 — Package & Download Submission

```python
pack_cmd = [sys.executable, "pack_submission.py",
            "--scenes", *SCENES_TO_TRAIN]
result = subprocess.run(pack_cmd, cwd=str(PROJECT_ROOT))
if result.returncode == 0:
    print("✅ ZIP ready!")
    from google.colab import files
    files.download(str(PROJECT_ROOT / "submission_round1.zip"))
```

---

## Quick Reference — Scene IDs

| Set | Scenes |
|-----|--------|
| `public_set` | `hcm0031`, `hcm0034`, `HCM0181`, `HCM0193`, `HCM0204` |
| `private_set1` | `HCM0249`, `HCM0254`, `HCM0276`, `HCM1439`, `HNI0131`, `HNI0265`, `HNI0366`, `HNI0437` |

---

## Tips

- **Split across sessions:** Train 2–3 scenes per Colab session. Use `--skip-existing` to resume.
- **Monitor VRAM:** If you get OOM, add `--no-random-bg` to training (saves ~10% VRAM).
- **Disable super-sampling:** If render OOM occurs, add `--no-supersample` to the render command.
- **Check renders visually:** After Step 7, browse `results/<scene_id>/` in Drive to inspect quality.
