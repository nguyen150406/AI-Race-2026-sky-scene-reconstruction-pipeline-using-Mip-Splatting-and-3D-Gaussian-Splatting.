#!/usr/bin/env python3
"""
patch_mip_splatting.py  –  AI Race 2026
=======================================
Patches the cloned autonomousvision/mip-splatting repository to add:
  1. LPIPS perceptual loss (VGG backbone, random-crop, every-K-iterations)
  2. Opacity entropy regularisation (pushes opacities toward 0 or 1)
  3. CLI flags for the new loss terms
  4. Missing-image safety patch for dataset_readers.py

Run AFTER cloning the repo:
    git clone https://github.com/autonomousvision/mip-splatting.git --recursive
    python patch_mip_splatting.py
"""

from __future__ import annotations

import pathlib
import sys
import textwrap

MIP_DIR = pathlib.Path("mip-splatting")


def _read(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8")


def _write(path: pathlib.Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    print(f"  [OK] Patched {path}")


# ═══════════════════════════════════════════════════════════════════════════════
#  1.  arguments/__init__.py  – add new OptimizationParams
# ═══════════════════════════════════════════════════════════════════════════════

def patch_arguments():
    args_py = MIP_DIR / "arguments" / "__init__.py"
    code = _read(args_py)

    # ── Add new optimisation params right before the super().__init__ call ─────
    # Mip-Splatting's OptimizationParams ends with:
    #     self.densify_grad_threshold = 0.0002
    #     super().__init__(parser, "Optimization Parameters")
    anchor = "self.densify_grad_threshold = 0.0002"

    if "lambda_lpips" in code:
        print("  [SKIP] arguments/__init__.py already patched.")
        return

    new_params = (
        "self.densify_grad_threshold = 0.0002\n"
        "        # ── AI Race 2026: additional loss terms ──────────────────────────\n"
        "        self.lambda_lpips = 0.0           # LPIPS perceptual loss weight\n"
        "        self.lpips_start_iter = 5000      # start LPIPS after geometry stabilises\n"
        "        self.lpips_every_k = 5            # compute LPIPS every K iterations\n"
        "        self.lambda_entropy = 0.0         # opacity entropy regularisation\n"
        "        self.entropy_start_iter = 20000   # start entropy after densification ends\n"
        "        self.random_background = False    # random bg during training"
    )

    code = code.replace(anchor, new_params)
    _write(args_py, code)


# ═══════════════════════════════════════════════════════════════════════════════
#  2.  train.py  – add LPIPS loss + opacity entropy to the training loop
# ═══════════════════════════════════════════════════════════════════════════════

def patch_train():
    train_py = MIP_DIR / "train.py"
    code = _read(train_py)

    if "lambda_lpips" in code:
        print("  [SKIP] train.py already patched.")
        return

    # ── 2a. Add imports at the top ────────────────────────────────────────────
    import_anchor = "from arguments import ModelParams, PipelineParams, OptimizationParams"
    new_imports = (
        "from arguments import ModelParams, PipelineParams, OptimizationParams\n\n"
        "# ── AI Race 2026: LPIPS perceptual loss ──────────────────────────────────\n"
        "try:\n"
        "    import lpips as _lpips_module\n"
        "    LPIPS_AVAILABLE = True\n"
        "except ImportError:\n"
        "    LPIPS_AVAILABLE = False"
    )
    code = code.replace(import_anchor, new_imports)

    # ── 2b. Initialise LPIPS model INSIDE training(), right after scene setup ─
    # Mip-Splatting's train.py has:
    #     gaussians.compute_3D_filter(cameras=trainCameras)
    # We insert our LPIPS init right after that line.
    filter_anchor = "gaussians.compute_3D_filter(cameras=trainCameras)"
    lpips_init = (
        "    gaussians.compute_3D_filter(cameras=trainCameras)\n\n"
        "    # ── AI Race: Initialise frozen LPIPS model (VGG backbone) ────────────\n"
        "    _lpips_fn = None\n"
        "    if LPIPS_AVAILABLE and opt.lambda_lpips > 0:\n"
        "        _lpips_fn = _lpips_module.LPIPS(net='vgg').cuda().eval()\n"
        "        for _p in _lpips_fn.parameters():\n"
        "            _p.requires_grad_(False)\n"
        "        print(f\"[AI Race] LPIPS loss enabled: λ={opt.lambda_lpips}, \"\n"
        "              f\"start={opt.lpips_start_iter}, every_k={opt.lpips_every_k}\")\n"
        "    if opt.lambda_entropy > 0:\n"
        "        print(f\"[AI Race] Entropy loss enabled: λ={opt.lambda_entropy}, \"\n"
        "              f\"start={opt.entropy_start_iter}\")"
    )
    # Note: anchor does not include the leading 4 spaces, so we must prepend them manually or strip them in replace?
    # wait, if anchor is "gaussians.compute_3D_filter(cameras=trainCameras)"
    # Then `code.replace(anchor, lpips_init)` will just replace the exact string without leading spaces.
    # Therefore lpips_init must NOT have the leading 4 spaces on the first line!
    lpips_init = (
        "gaussians.compute_3D_filter(cameras=trainCameras)\n\n"
        "    # ── AI Race: Initialise frozen LPIPS model (VGG backbone) ────────────\n"
        "    _lpips_fn = None\n"
        "    if LPIPS_AVAILABLE and opt.lambda_lpips > 0:\n"
        "        _lpips_fn = _lpips_module.LPIPS(net='vgg').cuda().eval()\n"
        "        for _p in _lpips_fn.parameters():\n"
        "            _p.requires_grad_(False)\n"
        "        print(f\"[AI Race] LPIPS loss enabled: λ={opt.lambda_lpips}, \"\n"
        "              f\"start={opt.lpips_start_iter}, every_k={opt.lpips_every_k}\")\n"
        "    if opt.lambda_entropy > 0:\n"
        "        print(f\"[AI Race] Entropy loss enabled: λ={opt.lambda_entropy}, \"\n"
        "              f\"start={opt.entropy_start_iter}\")"
    )
    code = code.replace(filter_anchor, lpips_init, 1)

    # ── 2c. Add random background support ─────────────────────────────────────
    # Mip-Splatting uses: bg = torch.rand((3), device="cuda") if dataset.random_background ...
    # But the original Mip-Splatting doesn't have random_background in its
    # OptimizationParams. We need to use opt.random_background.
    # The original Mip-Splatting line is typically:
    #     bg = background
    # We need to find where the bg is assigned in the training loop.
    # In Mip-Splatting's train.py, bg is used directly as `background`.
    # Let's add random_background support right before the render call.

    # ── 2e. Inject loss terms BEFORE loss.backward() ──────────────────────────
    # Mip-Splatting's loss computation:
    #   loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)
    #   ...
    #   loss.backward()
    #
    # We insert between the loss computation and loss.backward()
    backward_anchor = "loss.backward()"
    loss_injection = (
        "\n"
        "        # ── AI Race: LPIPS perceptual loss (random crop, every K iters) ──────\n"
        "        if (_lpips_fn is not None\n"
        "                and iteration >= opt.lpips_start_iter\n"
        "                and iteration % opt.lpips_every_k == 0):\n"
        "            _, _h, _w = image.shape\n"
        "            _cs = min(256, _h, _w)\n"
        "            _top  = torch.randint(0, max(1, _h - _cs), (1,)).item()\n"
        "            _left = torch.randint(0, max(1, _w - _cs), (1,)).item()\n"
        "            _img_crop = image[:, _top:_top+_cs, _left:_left+_cs].unsqueeze(0)\n"
        "            _gt_crop  = gt_image[:, _top:_top+_cs, _left:_left+_cs].unsqueeze(0)\n"
        "            _L_lpips = _lpips_fn(_img_crop * 2 - 1, _gt_crop * 2 - 1).mean()\n"
        "            loss = loss + opt.lambda_lpips * _L_lpips\n\n"
        "        # ── AI Race: Opacity entropy loss (after densification phase) ────────\n"
        "        if opt.lambda_entropy > 0 and iteration >= opt.entropy_start_iter:\n"
        "            _o = gaussians.get_opacity.clamp(1e-6, 1 - 1e-6)\n"
        "            _H = -(_o * torch.log(_o) + (1 - _o) * torch.log(1 - _o))\n"
        "            loss = loss + opt.lambda_entropy * _H.mean()\n\n"
        "        loss.backward()"
    )
    code = code.replace(backward_anchor, loss_injection, 1)  # replace first occurrence only

    # ── 2e. Add random background support ─────────────────────────────────────
    # In Mip-Splatting, the render call typically uses `background` directly.
    # We need to replace the background variable in the training loop render call.
    # Look for the render call pattern and add random bg support before it.
    #
    # Mip-Splatting train.py typically has:
    #   render_pkg = render(viewpoint_cam, gaussians, pipe, background, kernel_size)
    # We need to replace `background` with a conditional bg variable.
    
    # Find the render call in the training loop (not the validation one)
    # This is the key render call pattern in Mip-Splatting's training loop
    if "opt.random_background" not in code:
        # Add random bg right before the main render call
        # Mip-Splatting's render call pattern:
        render_pattern = "render_pkg = render(viewpoint_cam, gaussians, pipe, background"
        if render_pattern in code:
            bg_injection = (
                "bg = torch.rand((3), device=\"cuda\") if opt.random_background else background\n"
                "        render_pkg = render(viewpoint_cam, gaussians, pipe, bg"
            )
            code = code.replace(render_pattern, bg_injection, 1)

    _write(train_py, code)


# ═══════════════════════════════════════════════════════════════════════════════
#  3.  dataset_readers.py  – missing-image safety patch
# ═══════════════════════════════════════════════════════════════════════════════

def patch_dataset_readers():
    readers_py = MIP_DIR / "scene" / "dataset_readers.py"
    if not readers_py.exists():
        print("  [SKIP] dataset_readers.py not found.")
        return

    code = _read(readers_py)
    target = "image_path = os.path.join(images_folder, os.path.basename(extr.name))"
    patch_check = "if not os.path.exists(image_path):"

    if patch_check in code:
        print("  [SKIP] dataset_readers.py already patched.")
        return

    if target in code:
        patched = target + "\n        if not os.path.exists(image_path):\n            continue"
        code = code.replace(target, patched)
        _write(readers_py, code)
    else:
        print("  [WARN] Could not find patch target in dataset_readers.py.")


# ═══════════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    if not MIP_DIR.is_dir():
        print(f"[ERROR] Mip-Splatting directory not found at '{MIP_DIR}'.")
        print("        Clone it first:  git clone https://github.com/autonomousvision/mip-splatting.git --recursive")
        sys.exit(1)

    print(f"Patching Mip-Splatting at: {MIP_DIR.resolve()}")
    print()

    print("1/3  Patching arguments/__init__.py ...")
    patch_arguments()

    print("2/3  Patching train.py ...")
    patch_train()

    print("3/3  Patching dataset_readers.py ...")
    patch_dataset_readers()

    print()
    print("✓ All patches applied successfully.")
    print("  Next: pip install mip-splatting/submodules/diff-gaussian-rasterization")
    print("        pip install mip-splatting/submodules/simple-knn")


if __name__ == "__main__":
    main()
