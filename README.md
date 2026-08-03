# MIPS Sky

AI Race 2026 training and inference toolkit for sky-scene reconstruction using
Mip-Splatting and 3D Gaussian Splatting. The repository contains the orchestration
scripts, Colab/server instructions, evaluation utilities, and submission packer
needed to train scene models, render test poses, and build a competition
submission archive.

## Features

- End-to-end setup for Mip-Splatting and 3D Gaussian Splatting CUDA extensions.
- Scene undistortion pipeline for COLMAP `SIMPLE_RADIAL` camera models.
- Single-GPU and multi-GPU training entry points.
- Test-pose rendering and local evaluation utilities.
- Submission packaging workflow for AI Race 2026.
- Google Colab notebook and server runbooks for reproducible execution.

## Tech Stack

- Python 3.8+
- PyTorch with CUDA
- Mip-Splatting
- 3D Gaussian Splatting
- COLMAP
- NumPy, SciPy, OpenCV, Pillow, pandas, LPIPS, scikit-image

## Repository Structure

```text
.
├── AI_Race_2026_Colab.ipynb   # Colab workflow
├── INSTRUCTIONS_COLAB.md      # Colab setup and runbook
├── INSTRUCTIONS_SERVER.md     # GPU server setup and runbook
├── setup.sh                   # Environment setup and external repo bootstrap
├── requirements.txt           # Python dependencies
├── undistort_scenes.py        # COLMAP undistortion pipeline
├── train_pipeline.py          # Sequential scene training
├── train_parallel.py          # Multi-GPU scene training
├── render_test_poses.py       # Test-pose renderer
├── evaluate_local.py          # Local metric evaluation
├── pack_submission.py         # Submission archive builder
├── ensemble.py                # Result ensembling helper
└── data_structure_sample.txt  # Expected dataset layout
```

Large datasets, generated model outputs, cloned external repositories, and
submission archives are intentionally excluded from Git.

## Prerequisites

- Linux or Google Colab GPU runtime
- CUDA-capable NVIDIA GPU
- Python 3.8 or newer
- PyTorch built for your CUDA version
- `git`, `pip`, and `nvcc`
- COLMAP for scene undistortion

On a fresh server, install system-level tools first:

```bash
sudo apt update
sudo apt install -y git rclone colmap
```

## Installation

Clone this repository, then run the setup script from the project root:

```bash
bash setup.sh
source .env
```

`setup.sh` clones the upstream `gaussian-splatting` and `mip-splatting`
repositories, builds their CUDA extensions, applies the local competition
patches, and writes a machine-specific `.env` file.

## Data Layout

Place competition data under `data/phase1`:

```text
data/
└── phase1/
    ├── public_set/
    │   └── <scene_id>/
    │       ├── train/
    │       │   ├── images/
    │       │   └── sparse/0/
    │       └── test/test_poses.csv
    └── private_set1/
        └── <scene_id>/
            ├── train/
            │   ├── images/
            │   └── sparse/0/
            └── test/test_poses.csv
```

See `data_structure_sample.txt` for a fuller reference.

## Running the Pipeline

Prepare undistorted training scenes:

```bash
source .env
python undistort_scenes.py
```

Train scenes sequentially:

```bash
python train_pipeline.py --iterations 45000
```

Train scenes in parallel on multiple GPUs:

```bash
python train_parallel.py --gpus 0,1 --iterations 45000
```

Render test poses and package the final submission:

```bash
python render_test_poses.py
python pack_submission.py
```

Optional local evaluation:

```bash
python evaluate_local.py
```

## Environment Variables

The project uses `.env` only for local machine paths, especially `PYTHONPATH`
entries pointing to the cloned `mip-splatting` and `gaussian-splatting`
directories. Do not commit `.env`; use `.env.example` as the template.

## Notes

- `data/`, `output/`, `results/`, external cloned repositories, checkpoints,
  point clouds, and archives are ignored by Git.
- Use `INSTRUCTIONS_COLAB.md` for Colab execution and `INSTRUCTIONS_SERVER.md`
  for rented GPU servers.
- Generated submission archives such as `submission_round1.zip` should be stored
  outside Git, for example in cloud storage or GitHub Releases if needed.
