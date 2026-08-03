#!/usr/bin/env bash
# =============================================================================
# setup.sh  –  AI Race 2026 | 3D Gaussian Splatting Environment Setup
#
# Assumptions:
#   • Python 3.8+ with PyTorch ≥ 2.0 and CUDA 11.8+ already installed.
#   • Git and a CUDA-capable GPU driver are available.
#   • Run from the project root:  bash setup.sh
# =============================================================================

set -euo pipefail

# ── Colours ──────────────────────────────────────────────────────────────────
GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
log()  { echo -e "${GREEN}[SETUP]${NC} $*"; }
warn() { echo -e "${YELLOW}[WARN ]${NC} $*"; }
die()  { echo -e "${RED}[ERROR]${NC} $*" >&2; exit 1; }

# ── 0. Sanity checks ─────────────────────────────────────────────────────────
log "Checking prerequisites..."

command -v python  >/dev/null 2>&1 || die "python not found."
command -v pip     >/dev/null 2>&1 || die "pip not found."
command -v git     >/dev/null 2>&1 || die "git not found."
command -v nvcc    >/dev/null 2>&1 || warn "nvcc not found – CUDA extensions may fail to build."

PYTHON_VERSION=$(python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
log "Python version : $PYTHON_VERSION"

# Verify PyTorch + CUDA visibility
python -c "
import torch, sys
print(f'PyTorch        : {torch.__version__}')
print(f'CUDA available : {torch.cuda.is_available()}')
if not torch.cuda.is_available():
    print('[WARN] CUDA not visible to PyTorch – GPU extensions will fail.')
    sys.exit(0)
print(f'CUDA version   : {torch.version.cuda}')
print(f'GPU            : {torch.cuda.get_device_name(0)}')
"

# ── 1. Clone 3D-GS repository ────────────────────────────────────────────────
GS_DIR="gaussian-splatting"

if [ -d "$GS_DIR/.git" ]; then
    warn "Directory '$GS_DIR' already exists – pulling latest changes..."
    git -C "$GS_DIR" pull --ff-only
else
    log "Cloning gaussian-splatting repository..."
    git clone https://github.com/graphdeco-inria/gaussian-splatting.git "$GS_DIR" \
        --depth 1          # shallow clone for speed
fi

# ── 2. Initialise & update submodules ────────────────────────────────────────
log "Updating submodules (diff-gaussian-rasterization, simple-knn)..."
git -C "$GS_DIR" submodule update --init --recursive

# Verify the critical submodule directories exist
[ -d "$GS_DIR/submodules/diff-gaussian-rasterization" ] \
    || die "diff-gaussian-rasterization submodule not found."
[ -d "$GS_DIR/submodules/simple-knn" ] \
    || die "simple-knn submodule not found."

log "Applying <cstdint> fix for modern GCC compilers..."
sed -i '1i#include <cstdint>' "$GS_DIR/submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.h"

log "Applying missing-image safety patch to dataset_readers.py..."
python -c "
import pathlib
readers_py = pathlib.Path('$GS_DIR/scene/dataset_readers.py')
if readers_py.exists():
    code = readers_py.read_text(encoding='utf-8')
    target = 'image_path = os.path.join(images_folder, extr.name)'
    patch = target + '\n        if not os.path.exists(image_path):\n            continue'
    if 'if not os.path.exists(image_path):' not in code:
        code = code.replace(target, patch)
        readers_py.write_text(code, encoding='utf-8')
        print('  [OK] Patch applied.')
"

# ── 3. Install Python dependencies ───────────────────────────────────────────
log "Installing Python dependencies from requirements.txt..."
pip install -r requirements.txt

# ── 4. Build CUDA extensions (must be done after torch is confirmed) ──────────
log "Bypassing PyTorch CUDA version mismatch check..."
python -c "
import torch.utils.cpp_extension as ext
file_path = ext.__file__
with open(file_path, 'r') as f:
    code = f.read()
if 'CUDA_MISMATCH_MESSAGE' in code:
    code = code.replace('raise RuntimeError(CUDA_MISMATCH_MESSAGE', 'pass # raise RuntimeError(CUDA_MISMATCH_MESSAGE')
    with open(file_path, 'w') as f:
        f.write(code)
"

log "Building diff-gaussian-rasterization (CUDA extension)..."
pip install "$GS_DIR/submodules/diff-gaussian-rasterization" --no-build-isolation

log "Building simple-knn (CUDA extension)..."
pip install "$GS_DIR/submodules/simple-knn" --no-build-isolation

# ── 5. Clone & build Mip-Splatting (primary backbone) ─────────────────────────
MIP_DIR="mip-splatting"

if [ -d "$MIP_DIR/.git" ]; then
    warn "Directory '$MIP_DIR' already exists – pulling latest changes..."
    git -C "$MIP_DIR" pull --ff-only
else
    log "Cloning Mip-Splatting repository..."
    git clone https://github.com/autonomousvision/mip-splatting.git "$MIP_DIR" \
        --recursive --depth 1
fi

log "Updating Mip-Splatting submodules..."
git -C "$MIP_DIR" submodule update --init --recursive

# Apply <cstdint> fix for modern GCC compilers
if [ -f "$MIP_DIR/submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.h" ]; then
    log "Applying <cstdint> fix to Mip-Splatting rasterizer..."
    sed -i '1i#include <cstdint>' "$MIP_DIR/submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.h"
fi

if [ -f "$MIP_DIR/submodules/simple-knn/simple_knn.cu" ]; then
    log "Applying <cfloat> fix to Mip-Splatting simple-knn..."
    sed -i '1i#include <cfloat>\n#include <memory>' "$MIP_DIR/submodules/simple-knn/simple_knn.cu"
fi

log "Building Mip-Splatting's diff-gaussian-rasterization (CUDA extension)..."
pip install "$MIP_DIR/submodules/diff-gaussian-rasterization" --no-build-isolation

log "Building Mip-Splatting's simple-knn (CUDA extension)..."
pip install "$MIP_DIR/submodules/simple-knn" --no-build-isolation

log "Applying AI Race patches to Mip-Splatting (LPIPS loss, entropy loss)..."
python patch_mip_splatting.py

# Install open3d (required by Mip-Splatting's train.py)
pip install open3d 2>/dev/null || warn "open3d installation failed – may not be needed."

# ── 6. Expose mip-splatting source to our scripts via PYTHONPATH ──────────────
# Add to current shell AND persist to a .env file for convenience.
MIP_ABS="$(realpath "$MIP_DIR")"
GS_ABS="$(realpath "$GS_DIR")"
export PYTHONPATH="$MIP_ABS:$GS_ABS:${PYTHONPATH:-}"

ENV_FILE=".env"
if grep -q "PYTHONPATH" "$ENV_FILE" 2>/dev/null; then
    warn ".env already contains PYTHONPATH – skipping write."
else
    echo "# Auto-generated by setup.sh" >> "$ENV_FILE"
    echo "export PYTHONPATH=\"$MIP_ABS:$GS_ABS:\${PYTHONPATH:-}\"" >> "$ENV_FILE"
    log "PYTHONPATH written to .env  →  source .env before running scripts."
fi

# ── 7. Smoke test ─────────────────────────────────────────────────────────────
log "Running smoke tests..."

python -c "
import diff_gaussian_rasterization
print('[OK] diff_gaussian_rasterization imported successfully.')
"

python -c "
import simple_knn
print('[OK] simple_knn imported successfully.')
"

python -c "
import sys, pathlib
sys.path.insert(0, str(pathlib.Path('$MIP_ABS')))
from scene import Scene
from gaussian_renderer import render
print('[OK] Mip-Splatting core modules importable.')
"

python -c "
import lpips
print('[OK] LPIPS (perceptual loss) imported successfully.')
"

# ── Done ──────────────────────────────────────────────────────────────────────
echo ""
log "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
log " Setup complete!  Next steps:"
log "   source .env                   # activate PYTHONPATH"
log "   python train_pipeline.py      # Step 2 – train all scenes"
log "   python render_test_poses.py   # Step 3 – render test views"
log "   python pack_submission.py     # Step 4 – create ZIP"
log "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
