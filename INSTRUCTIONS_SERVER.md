# 🖥️ Training All Scenes on a Rented Server

> **Use this guide** to train the AI Race 2026 scenes on a rented GPU server
> (e.g. Vast.ai, RunPod, Lambda Labs, Google Cloud, AWS).
> This covers everything from zero — OS setup, conda, PyTorch, building
> CUDA extensions, uploading data, training (single or all scenes), rendering,
> evaluation, and downloading the submission ZIP.

---

## Requirements

| Requirement | Minimum | Recommended |
|-------------|---------|-------------|
| **GPU** | 1× RTX 3090 (24 GB) | 2× RTX 4090 / A100 |
| **VRAM** | 16 GB | 24 GB+ |
| **RAM** | 32 GB | 64 GB |
| **Disk** | 50 GB free | 100 GB+ |
| **OS** | Ubuntu 20.04+ | Ubuntu 22.04 |
| **CUDA driver** | 11.8+ | 12.1+ |

> 💡 **Vast.ai / RunPod**: Look for images with "PyTorch" or "CUDA" pre-installed.
> They skip Steps 1–3 entirely.

---

## Step 0 — Connect to the Server

```bash
# SSH into your server
ssh root@<SERVER_IP> -p <PORT>

# Or if using Vast.ai / RunPod, use their web terminal
```

---

## Step 1 — Install System Dependencies

```bash
# Update package lists
apt-get update

# Install essentials
apt-get install -y \
    git \
    build-essential \
    cmake \
    wget \
    curl \
    unzip \
    colmap \
    libglm-dev \
    libglew-dev \
    libglfw3-dev

# Verify NVIDIA driver is present
nvidia-smi
# You should see your GPU(s) listed. If not, install the NVIDIA driver first.
```

---

## Step 2 — Install Miniconda

> ⚠️ **Skip this** if your server image already has conda or Python 3.10+.

```bash
# Download Miniconda
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O miniconda.sh

# Install (non-interactive, to /root/miniconda3)
bash miniconda.sh -b -p $HOME/miniconda3

# Add conda to PATH
eval "$($HOME/miniconda3/bin/conda shell.bash hook)"
conda init bash
source ~/.bashrc

# Verify
conda --version
python --version
```

---

## Step 3 — Create Conda Environment & Install PyTorch

```bash
# Create a fresh environment
conda create -n gs python=3.10 -y
conda activate gs

# Install PyTorch with CUDA 12.1
# (check https://pytorch.org for the exact command matching your CUDA version)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Verify PyTorch sees the GPU
python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA:    {torch.version.cuda}')
print(f'GPU:     {torch.cuda.get_device_name(0)}')
assert torch.cuda.is_available(), 'CUDA not available!'
print('✓ GPU ready')
"
```

> 💡 **CUDA version mismatch?** Check your driver version with `nvidia-smi`.
> Then match the PyTorch CUDA version:
> - Driver 525+ → `cu118` or `cu121`
> - Driver 535+ → `cu121` or `cu124`
> - Driver 550+ → `cu124`

---

## Step 4 — Clone the Project & Upload Data

### 4a. Clone the project code

```bash
# Navigate to your workspace
cd /root  # or wherever you want the project

# Clone your repo
git clone https://github.com/<YOUR_USERNAME>/airace.git
cd airace
```

### 4b. Upload competition data

You need to get the competition data onto the server. Choose one method:

**Option A — SCP from your local machine (slowest):**
```bash
# Run this ON YOUR LOCAL MACHINE (not the server)
scp -P <PORT> data_phase1.zip root@<SERVER_IP>:/root/airace/
```

**Option B — wget from a shared link (faster):**
```bash
# If you've uploaded data to Google Drive or a file host:
wget "https://your-link-here/data_phase1.zip" -O data_phase1.zip
```

**Option C — rclone from Google Drive (recommended for large data):**
```bash
# Install rclone
curl https://rclone.org/install.sh | bash

# Configure Google Drive remote (interactive)
rclone config
# Follow prompts: name it "gdrive", type "drive", etc.

# Copy data
rclone copy gdrive:AI_RACE_2026/data /root/airace/data --progress
```

### 4c. Unzip and verify data structure

```bash
# If you uploaded a ZIP:
unzip -q data_phase1.zip -d data/

# Verify the structure
ls data/phase1/public_set/
# Should show: hcm0031  hcm0034  HCM0181  HCM0193  HCM0204

ls data/phase1/private_set1/
# Should show: HCM0249  HCM0254  HCM0276  HCM1439  HNI0131  HNI0265  HNI0366  HNI0437

# Verify one scene has the expected sub-structure
ls data/phase1/public_set/hcm0031/train/images/ | head -5
ls data/phase1/public_set/hcm0031/train/sparse/0/
# Should show: cameras.bin  images.bin  points3D.bin
```

---

## Step 5 — Build Gaussian Splatting & CUDA Extensions

```bash
cd /root/airace
conda activate gs

# Run the setup script (clones Mip-Splatting & 3D-GS, builds CUDA extensions, patches losses)
bash setup.sh

# Source the environment variables
source .env
```

> ⏱️ **Time:** ~5–10 min for CUDA extension compilation.

### If setup.sh fails

**Error: `cstdint` missing (GCC 13+):**
```bash
# The setup.sh already patches this, but if it didn't:
sed -i '1i#include <cstdint>' mip-splatting/submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.h
```

**Error: `nvcc not found`:**
```bash
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
# Then re-run: bash setup.sh
```

**Error: CUDA architecture mismatch:**
```bash
# Set the correct compute capability for your GPU
python -c "import torch; print(torch.cuda.get_device_capability())"
# e.g. (8, 9) → set TORCH_CUDA_ARCH_LIST="8.9"
export TORCH_CUDA_ARCH_LIST="8.9"
# Then re-run the pip install commands from setup.sh
```

---

## Step 6 — Undistort All Scenes (One-Time Only)

> **Why?** All 13 scenes use SIMPLE_RADIAL cameras. 3D-GS requires PINHOLE.
> This step converts them using COLMAP's `image_undistorter`.

```bash
cd /root/airace
conda activate gs
source .env

# Verify COLMAP is installed
colmap help | head -1

# Run undistortion for all scenes
python undistort_scenes.py
```

> ⏱️ **Time:** ~2–4 min per scene × 13 scenes = **30–50 min total** (one-time).

### Verify undistortion succeeded

```bash
# Every scene should now have train_undistorted/
ls data/phase1/public_set/hcm0031/train_undistorted/sparse/0/
# Should show: cameras.bin  images.bin  points3D.bin

# Check camera model is now PINHOLE
python -c "
import struct
with open('data/phase1/public_set/hcm0031/train_undistorted/sparse/0/cameras.bin', 'rb') as f:
    num = struct.unpack('<Q', f.read(8))[0]
    _ = struct.unpack('<i', f.read(4))[0]
    model_id = struct.unpack('<i', f.read(4))[0]
    models = {0: 'SIMPLE_PINHOLE', 1: 'PINHOLE'}
    print(f'Camera model: {models.get(model_id, f\"UNKNOWN({model_id})\")}'  )
"
# Should print: Camera model: PINHOLE
```

---

## Step 7 — Training

You can train a single scene to verify your setup, or train all 13 scenes at once.

### Option A — Train One Scene (Testing / Single GPU)

It's highly recommended to train one scene first to ensure everything works without waiting 5 hours.

```bash
cd /root/airace
conda activate gs
source .env

# Train only hcm0031
python train_pipeline.py --scenes hcm0031
```

### Option B — Train All Scenes (Multi-GPU Recommended)

```bash
cd /root/airace
conda activate gs
source .env

# Train on 2 GPUs in parallel (distributes scenes automatically)
python train_parallel.py --gpus 0,1

# If you only have 1 GPU, use train_pipeline.py to run them sequentially:
# python train_pipeline.py
```

### Option C — Resume after interruption

```bash
# --skip-existing skips scenes that already have a point_cloud.ply at iteration 45000
python train_parallel.py --gpus 0,1 --skip-existing
```

### Option D — Train specific scenes only

```bash
python train_parallel.py --gpus 0,1 --scenes hcm0031 HCM0181 HCM0193
```

> ⏱️ **Estimated training time at 45k iterations:**
>
> | GPU | Per Scene | All 13 Scenes (1 GPU) | All 13 Scenes (2 GPUs) |
> |-----|-----------|----------------------|------------------------|
> | RTX 3090 | ~45 min | ~10 h | ~5 h |
> | RTX 4090 | ~25 min | ~5.5 h | ~2.8 h |
> | A100 | ~20 min | ~4.3 h | ~2.2 h |

### Monitor training progress

```bash
# Watch a specific scene's training log in real-time
tail -f output/hcm0031_train.log

# Check how many scenes are done
ls output/*/point_cloud/iteration_45000/point_cloud.ply 2>/dev/null | wc -l
# Should reach 13 when all scenes are complete

# Check GPU utilization
watch -n 2 nvidia-smi
```

### Verify training completed

```bash
# All 13 scenes should have a PLY at iteration 45000
for scene in output/*/; do
    scene_name=$(basename "$scene")
    ply="$scene/point_cloud/iteration_45000/point_cloud.ply"
    if [ -f "$ply" ]; then
        size=$(du -h "$ply" | cut -f1)
        echo "✓ $scene_name  ($size)"
    else
        echo "✗ $scene_name  MISSING"
    fi
done
```

---

## Step 8 — Render All Test Poses

```bash
cd /root/airace
conda activate gs
source .env

# Render with 2× super-sampling (default, recommended)
python render_test_poses.py --iteration 45000

# If you get CUDA OOM, disable super-sampling:
# python render_test_poses.py --iteration 45000 --no-supersample
```

> ⏱️ **Time:** ~1–3 min per scene = **15–40 min total** for all 13 scenes.

### Verify renders

```bash
# Check all scenes have rendered images
for dir in results/*/; do
    scene=$(basename "$dir")
    count=$(ls "$dir" | wc -l)
    echo "$scene: $count images"
done

# Quick visual sanity check — mean pixel values should NOT be near 0 or 255
python -c "
from PIL import Image
import numpy as np, os
for scene_dir in sorted(os.listdir('results')):
    imgs = os.listdir(f'results/{scene_dir}')
    if imgs:
        img = np.array(Image.open(f'results/{scene_dir}/{imgs[0]}'))
        mean = img.mean()
        status = '✓' if 30 < mean < 230 else '⚠️ SUSPICIOUS'
        print(f'{status} {scene_dir}: mean={mean:.1f}, size={img.shape[1]}x{img.shape[0]}')
"
```

---

## Step 9 — Evaluate Locally

Check how well your models performed against the ground-truth test images. This script mimics the competition server's scoring logic (PSNR, SSIM, and LPIPS).

```bash
cd /root/airace
conda activate gs
source .env

# Evaluate all rendered scenes
python evaluate_local.py

# Evaluate a specific scene
# python evaluate_local.py --scenes hcm0031

# Save metrics to a JSON file
# python evaluate_local.py --output-json metrics.json
```

---

## Step 10 — Package Submission ZIP

```bash
cd /root/airace
conda activate gs

python pack_submission.py
```

This will:
1. Validate every rendered image exists and has correct dimensions (1320×989)
2. Create `submission_round1.zip`

Expected output:
```
[OK]   Scene 'hcm0031'      15 / 15 images validated.
[OK]   Scene 'HCM0181'      15 / 15 images validated.
...
✓  submission_round1.zip is ready for submission!
```

---

## Step 11 — Download the ZIP

### Option A — SCP to your local machine

```bash
# Run this ON YOUR LOCAL MACHINE
scp -P <PORT> root@<SERVER_IP>:/root/airace/submission_round1.zip .
```

### Option B — Upload to Google Drive with rclone

```bash
# On the server
rclone copy submission_round1.zip gdrive:AI_RACE_2026/ --progress
```

### Option C — Direct download (if server has a web file manager)

Most providers (Vast.ai, RunPod) have a file browser in the web UI — just
navigate to `/root/airace/submission_round1.zip` and download.

---

## Troubleshooting

### CUDA Out of Memory (OOM) during training

```bash
# Option 1: Reduce resolution (renders at 1/2 of training images)
python train_pipeline.py -r 2

# Option 2: Disable random background (saves ~10% VRAM)
python train_pipeline.py --no-random-bg

# Option 3: Use fewer iterations (still better than default 30k)
python train_pipeline.py --iterations 35000
```

### CUDA OOM during rendering

```bash
# Disable super-sampling (renders at native 1320×989 instead of 2640×1978)
python render_test_poses.py --iteration 45000 --no-supersample
```

### `ModuleNotFoundError: diff_gaussian_rasterization`

```bash
# Re-build CUDA extensions
source .env
pip install mip-splatting/submodules/diff-gaussian-rasterization --no-build-isolation
pip install mip-splatting/submodules/simple-knn --no-build-isolation
```

### `Failed building wheel for simple_knn` (GCC 13+ Error)

Modern Ubuntu versions (24.04+) have stricter C++ compilers that require explicit imports (often throwing `identifier "FLT_MAX" is undefined`). Run this to patch the C++ file and try again:
```bash
sed -i '1i#include <cfloat>\n#include <memory>' mip-splatting/submodules/simple-knn/simple_knn.cu
pip install mip-splatting/submodules/simple-knn --no-build-isolation
```

### `AssertionError` or `3D-GS aborted` on a scene

Most likely a camera model issue. Verify undistortion ran:
```bash
ls data/phase1/public_set/<scene>/train_undistorted/sparse/0/
# Must contain cameras.bin, images.bin, points3D.bin
# If missing, re-run: python undistort_scenes.py --scenes <scene> --force
```

### Training seems stuck / very slow

```bash
# Check GPU utilization (should be 90%+)
nvidia-smi

# If GPU util is low, check if training is I/O bottlenecked
# (common with network-mounted storage). Copy data to local SSD:
cp -r data/ /tmp/data_local/
python train_pipeline.py --data-root /tmp/data_local/phase1
```

---

## Full Pipeline — Copy-Paste Quick Start

For an **already-configured server** with CUDA + conda, here is the exact end-to-end workflow to validate on the public set first, then train and submit the private set:

```bash
# ── Setup (one-time) ─────────────────────────────────────────────
cd /root
git clone https://github.com/<YOUR_USERNAME>/airace.git && cd airace

conda create -n gs python=3.10 -y && conda activate gs
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

bash setup.sh && source .env

# Upload/extract data to data/phase1/ (see Step 4b)
python undistort_scenes.py
python generate_sky_masks.py


# ── 1. Validate on Public Set (Test Pipeline) ────────────────────
# Train all public scenes (5 scenes)
python train_parallel.py --gpus 0,1 --public

# Render test poses for public scenes
python render_test_poses.py --public

# Evaluate your models to see your local PSNR/SSIM/LPIPS scores
python evaluate_local.py --public

# ── 2. Run on Private Set (Leaderboard Submission) ───────────────
# If you are happy with the public score, train the private scenes (8 scenes)
python train_parallel.py --gpus 0,1 --private

python train_parallel.py --gpus 0,1 --private --output-root output_seed1
python train_parallel.py --gpus 0,1 --private --output-root output_seed2
# Render test poses for private scenes
python render_test_poses.py --private
python render_test_poses.py --sets private_set1 --jpeg-quality 98


python render_test_poses.py --private --output-root output_seed1 --results-root results_seed1
python render_test_poses.py --private --output-root output_seed2 --results-root results_seed2
python ensemble.py --dirs results_seed1 results_seed2 --out results --jpeg-quality 98

# ── 3. Submit ────────────────────────────────────────────────────
# Package the predictions (script automatically validates formats/dimensions)
python pack_submission.py

# ── Download ─────────────────────────────────────────────────────
# scp submission_round1.zip to your local machine
```

---

## Optimised Training Settings Reference

These are the defaults already baked into `train_pipeline.py` and
`train_parallel.py`. You don't need to pass them manually.

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `--iterations` | 45000 | Extended training for complex scenes |
| `--densify_grad_threshold` | 0.0002 | More splats on thin tower structures |
| `--densify_until_iter` | 20000 | Extended densification window |
| `--opacity_reset_interval` | 4000 | Less aggressive opacity resets |
| `--lambda_dssim` | 0.2 | Standard SSIM weight (balanced with L1) |
| `--lambda_lpips` | 0.10 | Adds VGG-based perceptual loss |
| `--lambda_entropy` | 0.01 | Bimodal opacity regularisation (removes floaters) |
| `--random_background` | False | Prevents train/test background mismatch |
| **Backbone** | Mip-Splatting | Built-in 3D/2D anti-aliasing |
