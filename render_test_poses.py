#!/usr/bin/env python3
"""
render_test_poses.py  –  AI Race 2026 | 3D Gaussian Splatting Custom Inference
================================================================================
Loads a trained 3D-GS model for every scene and renders novel views whose
camera poses are defined in  test/test_poses.csv.

Why a custom script?
    The official 3D-GS  render.py  only renders cameras that were registered
    during COLMAP reconstruction.  Our test poses are a separate hold-out set
    stored in a CSV – they are never seen during training.

Coordinate-system contract (CRITICAL – verified against 3D-GS source)
----------------------------------------------------------------------
COLMAP stores camera extrinsics as:
    qvec  (qw, qx, qy, qz) – quaternion of the **world-to-camera** rotation
    tvec  (tx, ty, tz)      – **world-to-camera** translation vector

So:  x_cam = R_w2c @ x_world + t_w2c

The 3D-GS dataset reader (scene/dataset_readers.py, line 93) loads them as:
    R  =  np.transpose( qvec2rotmat(qvec) )   # stores R_c2w  (camera-to-world)
    T  =  np.array(tvec)                       # keeps  t_w2c  (world-to-camera)

getWorld2View2(R, T) in utils/graphics_utils.py then reconstructs W2C by
doing  Rt[:3,:3] = R.T  (which equals R_c2w.T = R_w2c) and  Rt[:3,3] = T.
The result is returned and then .transpose(0,1) to produce column-major W2C
for the CUDA rasterizer.

We follow the EXACT same pattern here.

Projection-matrix math
----------------------
3D-GS uses an OpenGL-style projection matrix where the camera looks down +Z
(COLMAP / computer-vision convention) and NDC x,y ∈ [-1, 1].

For a camera with principal point (cx, cy) – which may be off-centre –
the asymmetric frustum at the near plane is:
    left   = −(cx / fx) · znear
    right  =  (W − cx) / fx · znear
    bottom = −(cy / fy) · znear          # minimum Y (top row of image, v=0)
    top    =  (H − cy) / fy · znear      # maximum Y (bottom row, v=H)

This gives a correct pinhole projection for any (cx, cy) value.
When cx = W/2 and cy = H/2, it degenerates to the standard symmetric FoV form.

Usage
-----
    # Render all scenes at the iteration saved by train_pipeline.py:
    python render_test_poses.py

    # Specific scenes, custom iteration, white background:
    python render_test_poses.py --scenes hcm0031 HCM0181 --iteration 30000 --white-bg

    # Dry-run – just show what would be rendered:
    python render_test_poses.py --dry-run
"""

from __future__ import annotations

import argparse
import math
import sys
import logging
import struct
import time
from datetime import timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image as PILImage

# ── Path bootstrap ────────────────────────────────────────────────────────────────────
# Ensure the mip-splatting repo is on sys.path so we can import its
# modules (GaussianModel, render, etc.) without installing them as a package.
_SCRIPT_DIR = Path(__file__).resolve().parent
_GS_DIR = _SCRIPT_DIR / "mip-splatting"

# Fallback to gaussian-splatting if mip-splatting is not available
if not _GS_DIR.is_dir():
    _GS_DIR = _SCRIPT_DIR / "gaussian-splatting"

if not _GS_DIR.is_dir():
    sys.exit(
        f"[ERROR] Neither mip-splatting nor gaussian-splatting repo found.\n"
        "        Run  bash setup.sh  first."
    )

if str(_GS_DIR) not in sys.path:
    sys.path.insert(0, str(_GS_DIR))

# Deferred imports (require the path above to be set first)
try:
    from scene.gaussian_model import GaussianModel
    from gaussian_renderer import render as gs_render
except ImportError as e:
    sys.exit(
        f"[ERROR] Cannot import Mip-Splatting modules: {e}\n"
        "        Run  bash setup.sh  to build the CUDA extensions."
    )

# ── Configuration ─────────────────────────────────────────────────────────────

DATA_ROOT    = Path("data/phase1")
SET_DIRS     = ["public_set", "private_set1"]
OUTPUT_ROOT  = Path("output")
RESULTS_ROOT = Path("results")

DEFAULT_ITERATION = 45000
DEFAULT_SH_DEGREE = 3

# Super-sampling: render at Nx resolution and downsample with LANCZOS.
# This produces anti-aliased output that reduces LPIPS (perceptual noise).
# Set to 1 to disable.  2 is the sweet spot (4× pixel count, manageable VRAM).
SUPERSAMPLE_FACTOR = 2

# Keep the final JPEG deterministic and avoid Pillow's default 4:2:0 chroma
# subsampling, which visibly harms fine coloured edges in these scenes.
JPEG_QUALITY = 100

ZNEAR = 0.01
ZFAR  = 100.0

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
#  Camera math
# ══════════════════════════════════════════════════════════════════════════════

def qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    """
    Convert a quaternion (qw, qx, qy, qz) to a 3×3 rotation matrix.

    Identical to the implementation in scene/colmap_loader.py so that our
    quaternion → R_w2c conversion is byte-for-byte consistent with how 3D-GS
    processes COLMAP data.

    The quaternion is normalised internally to guard against floating-point
    drift in the CSV values.
    """
    qw, qx, qy, qz = qvec.astype(np.float64)
    # Normalise
    norm = math.sqrt(qw**2 + qx**2 + qy**2 + qz**2)
    qw, qx, qy, qz = qw / norm, qx / norm, qy / norm, qz / norm

    return np.array([
        [
            1 - 2 * (qy**2 + qz**2),
                2 * (qx*qy - qw*qz),
                2 * (qx*qz + qw*qy),
        ],
        [
                2 * (qx*qy + qw*qz),
            1 - 2 * (qx**2 + qz**2),
                2 * (qy*qz - qw*qx),
        ],
        [
                2 * (qx*qz - qw*qy),
                2 * (qy*qz + qw*qx),
            1 - 2 * (qx**2 + qy**2),
        ],
    ], dtype=np.float64)


def build_world_view_transform(
    qvec: np.ndarray,   # (qw, qx, qy, qz) – COLMAP world-to-camera rotation
    tvec: np.ndarray,   # (tx, ty, tz)      – COLMAP world-to-camera translation
) -> torch.Tensor:
    """
    Construct  world_view_transform  exactly as the 3D-GS Camera class does.

    3D-GS stores cameras with:
        R  = R_c2w = qvec2rotmat(qvec).T   (camera-to-world rotation)
        T  = tvec                           (world-to-camera translation)

    getWorld2View2(R, T) then reconstructs:
        W2C = [R.T | T]    (which equals [R_w2c | t_w2c])
              [0   | 1 ]

    And the Camera class stores:
        world_view_transform = torch.tensor(W2C).transpose(0, 1)
        (column-major layout expected by the CUDA rasterizer)

    We replicate that exact sequence here.
    """
    R_w2c = qvec2rotmat(qvec).astype(np.float32)   # world-to-camera rotation
    t_w2c = tvec.astype(np.float32)                 # world-to-camera translation

    # Build standard 4×4 world-to-camera matrix  [R_w2c | t_w2c; 0 0 0 1]
    W2C = np.eye(4, dtype=np.float32)
    W2C[:3, :3] = R_w2c
    W2C[:3,  3] = t_w2c

    # Transpose to column-major for the CUDA rasterizer (same as 3D-GS Camera)
    return torch.tensor(W2C, dtype=torch.float32).transpose(0, 1).cuda()


def build_projection_matrix(
    fx: float, fy: float,
    cx: float, cy: float,
    width: int, height: int,
    znear: float = ZNEAR,
    zfar:  float = ZFAR,
) -> torch.Tensor:
    """
    Build an OpenGL-style projection matrix from pinhole intrinsics.

    Handles off-centre principal points (cx ≠ W/2, cy ≠ H/2) by computing
    the asymmetric frustum planes directly from the intrinsics.

    The matrix maps view-space coordinates (camera looks down +Z, Y-down,
    matching COLMAP's convention) to NDC with x,y ∈ [-1, 1].

    Frustum planes at the near plane:
        left   = −(cx / fx) · znear      ←  pixel column  0
        right  =  (W − cx) / fx · znear  ←  pixel column  W
        bottom = −(cy / fy) · znear      ←  pixel row     0  (top of image)
        top    =  (H − cy) / fy · znear  ←  pixel row     H  (bottom of image)

    Returns column-major (transposed) matrix on GPU, same convention as
    getProjectionMatrix() in utils/graphics_utils.py.
    """
    left   = -(cx / fx)           * znear
    right  =  ((width  - cx) / fx) * znear
    bottom = -(cy / fy)           * znear
    top    =  ((height - cy) / fy) * znear

    P = torch.zeros(4, 4, dtype=torch.float32)
    z_sign = 1.0                    # 3D-GS uses +Z into scene (CV convention)

    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top   - bottom)
    P[0, 2] = (right + left)   / (right - left)   # X principal-point shift
    P[1, 2] = (top   + bottom) / (top   - bottom)  # Y principal-point shift
    P[3, 2] = z_sign
    P[2, 2] = z_sign * zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)

    # Transpose to column-major (same as 3D-GS Camera)
    return P.transpose(0, 1).cuda()


# ══════════════════════════════════════════════════════════════════════════════
#  Minimal camera object  (duck-typed to satisfy gaussian_renderer.render())
# ══════════════════════════════════════════════════════════════════════════════

class TestCamera:
    """
    Lightweight camera that exposes exactly the attributes accessed by
    gaussian_renderer.render() and GaussianRasterizationSettings:

        • image_width, image_height  (int)
        • FoVx, FoVy                 (float, radians)
        • world_view_transform       (4×4 CUDA tensor, column-major W2C)
        • full_proj_transform        (4×4 CUDA tensor)
        • camera_center              (3-vector CUDA tensor, world-space)
    """

    __slots__ = (
        "image_width", "image_height",
        "FoVx", "FoVy",
        "world_view_transform",
        "full_proj_transform",
        "camera_center",
    )

    def __init__(
        self,
        world_view_transform: torch.Tensor,   # (4,4) column-major W2C on GPU
        projection_matrix:    torch.Tensor,   # (4,4) column-major proj on GPU
        FoVx: float,
        FoVy: float,
        image_width: int,
        image_height: int,
    ) -> None:
        self.world_view_transform = world_view_transform
        self.FoVx         = FoVx
        self.FoVy         = FoVy
        self.image_width  = image_width
        self.image_height = image_height

        # full_proj_transform = WVT @ PM  (both already column-major)
        # In 3D-GS: (wvt.unsqueeze(0).bmm(pm.unsqueeze(0))).squeeze(0)
        self.full_proj_transform = (
            world_view_transform.unsqueeze(0)
            .bmm(projection_matrix.unsqueeze(0))
            .squeeze(0)
        )

        # Camera centre in world space: WVT = W2C.T
        # → WVT.inverse() = (W2C.T).inverse() = C2W.T
        # → WVT.inverse()[3, :3] = C2W.T's last row first 3 = C2W[:3, 3] ✓
        self.camera_center = world_view_transform.inverse()[3, :3]


def read_colmap_camera(cameras_bin: Path) -> dict[str, float | int | str]:
    """Read the single shared camera used by one competition scene."""
    camera_models = {
        0: ("SIMPLE_PINHOLE", 3),
        1: ("PINHOLE", 4),
        2: ("SIMPLE_RADIAL", 4),
    }
    with cameras_bin.open("rb") as handle:
        num_cameras = struct.unpack("<Q", handle.read(8))[0]
        if num_cameras != 1:
            raise ValueError(f"Expected exactly one camera in {cameras_bin}, found {num_cameras}.")
        camera_id, model_id, width, height = struct.unpack("<iiQQ", handle.read(24))
        if model_id not in camera_models:
            raise ValueError(f"Unsupported camera model id {model_id} in {cameras_bin}.")
        model, num_params = camera_models[model_id]
        params = struct.unpack("<" + "d" * num_params, handle.read(8 * num_params))

    if model == "SIMPLE_RADIAL":
        focal, cx, cy, k1 = params
        return {"camera_id": camera_id, "model": model, "width": int(width), "height": int(height),
                "fx": float(focal), "fy": float(focal), "cx": float(cx), "cy": float(cy), "k1": float(k1)}
    if model == "SIMPLE_PINHOLE":
        focal, cx, cy = params
        return {"camera_id": camera_id, "model": model, "width": int(width), "height": int(height),
                "fx": float(focal), "fy": float(focal), "cx": float(cx), "cy": float(cy)}

    fx, fy, cx, cy = params
    return {"camera_id": camera_id, "model": model, "width": int(width), "height": int(height),
            "fx": float(fx), "fy": float(fy), "cx": float(cx), "cy": float(cy)}


def read_scene_calibrations(scene_path: Path) -> tuple[dict[str, float | int | str], dict[str, float | int | str]]:
    """Return original distorted and training-space PINHOLE calibrations."""
    distorted = read_colmap_camera(scene_path / "train" / "sparse" / "0" / "cameras.bin")
    undistorted = read_colmap_camera(scene_path / "train_undistorted" / "sparse" / "0" / "cameras.bin")
    if distorted["model"] != "SIMPLE_RADIAL":
        raise ValueError(f"Expected SIMPLE_RADIAL original camera for {scene_path.name}, got {distorted['model']}.")
    if undistorted["model"] not in {"SIMPLE_PINHOLE", "PINHOLE"}:
        raise ValueError(f"Expected PINHOLE training camera for {scene_path.name}, got {undistorted['model']}.")
    return distorted, undistorted


def camera_from_csv_row(
    row: "pd.Series",
    render_intrinsics: dict[str, float | int | str],
    supersample: int = 1,
) -> TestCamera:
    """
    Build a TestCamera from one row of test_poses.csv.

    CSV columns used:
        qw, qx, qy, qz  – COLMAP world-to-camera quaternion
        tx, ty, tz       – COLMAP world-to-camera translation
        fx, fy, cx, cy, width, height – retained for the final distorted
                                         output contract; rendering itself uses
                                         the supplied trained PINHOLE camera.

    Parameters
    ----------
    supersample : int
        Render scale factor.  When >1, all intrinsics (fx, fy, cx, cy) and
        image dimensions (W, H) are multiplied by this factor so the rasterizer
        produces a higher-resolution image that is later downsampled.
        The extrinsics (qvec, tvec) are unaffected.
    """
    qvec = np.array([row.qw, row.qx, row.qy, row.qz], dtype=np.float64)
    tvec = np.array([row.tx, row.ty, row.tz],          dtype=np.float64)
    # The model was trained on COLMAP's undistorted PINHOLE images, whose
    # intrinsics and canvas may differ slightly from the original CSV camera.
    # Render in that learned camera space, then warp back to the CSV space.
    fx = float(render_intrinsics["fx"]) * supersample
    fy = float(render_intrinsics["fy"]) * supersample
    cx = float(render_intrinsics["cx"]) * supersample
    cy = float(render_intrinsics["cy"]) * supersample
    W = int(render_intrinsics["width"]) * supersample
    H = int(render_intrinsics["height"]) * supersample

    WVT = build_world_view_transform(qvec, tvec)
    PM  = build_projection_matrix(fx, fy, cx, cy, W, H)

    # FoV angles – used by the rasterizer for tile culling bounds.
    # Derived from the FULL image extent (correct when cx≈W/2, cy≈H/2).
    # For the competition data: cx = W/2 = 660, cy ≈ H/2 = 494.5 → exact.
    # Note: FoV is scale-invariant  (W/(2*fx) is unchanged by supersample
    #       because both W and fx are multiplied by the same factor).
    FoVx = 2.0 * math.atan(W / (2.0 * fx))
    FoVy = 2.0 * math.atan(H / (2.0 * fy))

    return TestCamera(
        world_view_transform=WVT,
        projection_matrix=PM,
        FoVx=FoVx, FoVy=FoVy,
        image_width=W, image_height=H,
    )


def redistort_simple_radial(
    image: torch.Tensor,
    distorted: dict[str, float | int | str],
    undistorted: dict[str, float | int | str],
    output_width: int,
    output_height: int,
    supersample: int,
) -> torch.Tensor:
    """Warp a PINHOLE render back into the original SIMPLE_RADIAL pixel grid."""
    k1 = float(distorted["k1"])
    if abs(k1) < 1e-12:
        return torch.nn.functional.interpolate(
            image.unsqueeze(0), size=(output_height, output_width),
            mode="bilinear", align_corners=True,
        ).squeeze(0)

    device, dtype = image.device, image.dtype
    scale = float(supersample)
    fx_d, fy_d = float(distorted["fx"]) * scale, float(distorted["fy"]) * scale
    cx_d, cy_d = float(distorted["cx"]) * scale, float(distorted["cy"]) * scale
    fx_u, fy_u = float(undistorted["fx"]) * scale, float(undistorted["fy"]) * scale
    cx_u, cy_u = float(undistorted["cx"]) * scale, float(undistorted["cy"]) * scale

    ys, xs = torch.meshgrid(
        torch.arange(output_height, device=device, dtype=dtype),
        torch.arange(output_width, device=device, dtype=dtype), indexing="ij",
    )
    xd = (xs - cx_d) / fx_d
    yd = (ys - cy_d) / fy_d
    radius_d = torch.sqrt(xd.square() + yd.square())
    radius_u = radius_d.clone()

    # Solve r_d = r_u * (1 + k1 * r_u^2). Newton is more accurate near the
    # boundary than pipeline_1's fixed-point approximation.
    for _ in range(12):
        radius_u_sq = radius_u.square()
        residual = radius_u * (1.0 + k1 * radius_u_sq) - radius_d
        derivative = 1.0 + 3.0 * k1 * radius_u_sq
        derivative = torch.where(derivative.abs() < 1e-8, torch.full_like(derivative, 1e-8), derivative)
        radius_u = (radius_u - residual / derivative).clamp_min_(0.0)

    ray_scale = torch.where(radius_d > 1e-12, radius_u / radius_d, torch.ones_like(radius_d))
    source_x = xd * ray_scale * fx_u + cx_u
    source_y = yd * ray_scale * fy_u + cy_u
    _, source_height, source_width = image.shape
    grid_x = 2.0 * source_x / max(source_width - 1, 1) - 1.0
    grid_y = 2.0 * source_y / max(source_height - 1, 1) - 1.0
    grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0)
    return torch.nn.functional.grid_sample(
        image.unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=True,
    ).squeeze(0)


def save_submission_jpeg(image: PILImage.Image, out_path: Path, quality: int) -> None:
    """Save an RGB submission frame without Pillow's lossy default settings."""
    if out_path.suffix.lower() not in {".jpg", ".jpeg"}:
        raise ValueError(f"Submission image must be JPEG, got '{out_path.name}'.")
    image.convert("RGB").save(
        str(out_path), format="JPEG", quality=quality, subsampling=0, optimize=True, progressive=False,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  Pipeline params  (duck-typed to satisfy render())
# ══════════════════════════════════════════════════════════════════════════════

class PipelineConfig:
    """Minimal pipeline-params object consumed by gaussian_renderer.render()."""
    def __init__(self) -> None:
        self.debug                 = False
        self.convert_SHs_python    = False
        self.compute_cov3D_python  = False
        # Note: Mip-Splatting does not use 'antialiasing' param (AA is built-in).
        # We keep it for backward compatibility with vanilla 3D-GS.
        self.antialiasing          = False


# ══════════════════════════════════════════════════════════════════════════════
#  Model loading
# ══════════════════════════════════════════════════════════════════════════════

def find_ply(output_root: Path, scene_id: str, iteration: int) -> Optional[Path]:
    """
    Locate the trained Gaussian PLY for *scene_id*.

    Search order:
        1. output/<scene_id>/point_cloud/iteration_<iteration>/point_cloud_fused.ply  (preferred)
        2. output/<scene_id>/point_cloud/iteration_<iteration>/point_cloud.ply
        3. Latest iteration found under output/<scene_id>/point_cloud/
    """
    model_dir = output_root / scene_id
    if not model_dir.is_dir():
        return None

    if iteration > 0:
        iter_dir = model_dir / "point_cloud" / f"iteration_{iteration}"
        unfused = iter_dir / "point_cloud.ply"
        if unfused.is_file():
            return unfused

    # Auto-detect latest iteration
    pc_root = model_dir / "point_cloud"
    if pc_root.is_dir():
        plys = sorted(pc_root.glob("iteration_*/point_cloud.ply"))
        if plys:
            log.warning(
                "Exact iteration %d not found for '%s'; using '%s' instead.",
                iteration, scene_id, plys[-1],
            )
            return plys[-1]

    return None


def load_gaussians(ply_path: Path, sh_degree: int) -> GaussianModel:
    """Load a GaussianModel from a trained point_cloud.ply."""
    gaussians = GaussianModel(sh_degree)
    gaussians.load_ply(str(ply_path))
    gaussians.active_sh_degree = sh_degree
    return gaussians


# ══════════════════════════════════════════════════════════════════════════════
#  Per-scene rendering
# ══════════════════════════════════════════════════════════════════════════════

def render_scene(
    scene_id: str,
    scene_path: Path,
    ply_path: Path,
    results_root: Path,
    pipe: PipelineConfig,
    bg_color: torch.Tensor,
    sh_degree: int,
    supersample: int = 1,
    redistort: bool = True,
    jpeg_quality: int = JPEG_QUALITY,
    dry_run: bool = False,
) -> tuple[int, int]:
    """
    Render all poses in test_poses.csv for one scene.

    Returns
    -------
    (n_ok, n_fail) – counts of successfully and unsuccessfully rendered images.
    """
    csv_path = scene_path / "test" / "test_poses.csv"
    if not csv_path.is_file():
        log.error("CSV not found: %s – skipping scene.", csv_path)
        return 0, 0

    df = pd.read_csv(csv_path)
    n_poses = len(df)
    log.info("Scene '%s': %d poses to render.", scene_id, n_poses)

    out_dir = results_root / scene_id
    out_dir.mkdir(parents=True, exist_ok=True)

    if dry_run:
        for _, row in df.iterrows():
            log.info("  [DRY] Would render → %s", out_dir / str(row.image_name))
        return n_poses, 0

    distorted_camera, undistorted_camera = read_scene_calibrations(scene_path)
    log.info(
        "Scene '%s': render PINHOLE %dx%d, then redistort to SIMPLE_RADIAL %dx%d (k1=%+.6g).",
        scene_id,
        int(undistorted_camera["width"]), int(undistorted_camera["height"]),
        int(distorted_camera["width"]), int(distorted_camera["height"]),
        float(distorted_camera["k1"]),
    )

    # Load the trained Gaussian model ONCE per scene
    log.info("Loading model: %s", ply_path)
    gaussians = load_gaussians(ply_path, sh_degree)
    log.info(
        "Model loaded: %d Gaussians, SH degree %d.",
        gaussians.get_xyz.shape[0], sh_degree,
    )

    n_ok = 0
    n_fail = 0

    for idx, (_, row) in enumerate(df.iterrows()):
        image_name = str(row.image_name)
        out_path   = out_dir / image_name

        # Allow image_name to contain sub-directories (e.g. "seq/0001.png")
        out_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            cam = camera_from_csv_row(
                row, render_intrinsics=undistorted_camera, supersample=supersample
            )

            with torch.no_grad():
                # Mip-Splatting render() requires kernel_size parameter.
                # kernel_size=0.0: no extra 2D Mip filter at inference (filter
                # is already baked into the fused PLY). Use 0.1-0.3 for extra
                # anti-aliasing when novel views differ heavily from training.
                try:
                    render_pkg = gs_render(cam, gaussians, pipe, bg_color,
                                          kernel_size=0.0)
                except TypeError:
                    # Fallback for vanilla 3D-GS (no kernel_size parameter)
                    render_pkg = gs_render(cam, gaussians, pipe, bg_color)

            # rendered: (3, H, W) float32 tensor in [0, 1]
            rendered_tensor = render_pkg["render"]

            # Target resolution from CSV (what the submission must be)
            req_w, req_h = int(row.width), int(row.height)

            # ── Sanity check: detect broken / gray renders ────────────────
            mean_intensity = rendered_tensor.mean().item()
            if mean_intensity < 0.01 or mean_intensity > 0.99:
                log.warning(
                    "  [SANITY] %s: mean pixel intensity = %.4f "
                    "(expected ~0.3-0.7 for normal images). "
                    "Image may be broken!",
                    image_name, mean_intensity,
                )

            if redistort:
                # Warp at supersampled output resolution before LANCZOS. This
                # avoids losing detail around the nonlinear lens warp.
                rendered_tensor = redistort_simple_radial(
                    rendered_tensor,
                    distorted=distorted_camera,
                    undistorted=undistorted_camera,
                    output_width=req_w * supersample,
                    output_height=req_h * supersample,
                    supersample=supersample,
                )

            # Convert to uint8 only after geometric interpolation to preserve
            # float precision during resampling.
            img_np = (
                rendered_tensor.clamp(0, 1)
                .permute(1, 2, 0)
                .cpu()
                .numpy()
                * 255.0
                + 0.5
            ).astype(np.uint8)
            pil_img = PILImage.fromarray(img_np, mode="RGB")

            # ── Downsample if super-sampled ───────────────────────────────
            _, out_h, out_w = rendered_tensor.shape
            if out_w != req_w or out_h != req_h:
                pil_img = pil_img.resize(
                    (req_w, req_h), PILImage.LANCZOS
                )

            save_submission_jpeg(pil_img, out_path, quality=jpeg_quality)

            if (idx + 1) % 10 == 0 or (idx + 1) == n_poses:
                ss_tag = f" (SS {supersample}×)" if supersample > 1 else ""
                warp_tag = " redistorted" if redistort else " no-redistort"
                log.info(
                    "  [%d/%d]  %s  →  %s (%dx%d)%s%s",
                    idx + 1, n_poses, image_name, out_path.name,
                    req_w, req_h, ss_tag, warp_tag,
                )
            n_ok += 1

        except Exception as exc:
            log.error("  [ERR] %s: %s", image_name, exc, exc_info=True)
            n_fail += 1

    return n_ok, n_fail


# ══════════════════════════════════════════════════════════════════════════════
#  Scene discovery
# ══════════════════════════════════════════════════════════════════════════════

def find_scenes(data_root: Path, set_dirs: list[str]) -> list[tuple[str, Path]]:
    """Return sorted list of (scene_id, scene_path) that have a CSV and sparse dir."""
    scenes: list[tuple[str, Path]] = []
    for set_name in set_dirs:
        set_path = data_root / set_name
        if not set_path.is_dir():
            log.warning("Set directory not found: %s", set_path)
            continue
        for candidate in sorted(set_path.iterdir()):
            if not candidate.is_dir() or candidate.name.startswith("."):
                continue
            csv = candidate / "test" / "test_poses.csv"
            sparse = candidate / "train" / "sparse" / "0"
            if csv.is_file() and sparse.is_dir():
                scenes.append((candidate.name, candidate))
    return scenes


# ══════════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Render novel test views for all scenes using trained 3D-GS models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-root",    type=Path, default=DATA_ROOT)
    p.add_argument("--sets",         nargs="+", default=SET_DIRS, metavar="SET")
    p.add_argument("--output-root",  type=Path, default=OUTPUT_ROOT,
                   help="Root dir containing trained model sub-directories.")
    p.add_argument("--results-root", type=Path, default=RESULTS_ROOT,
                   help="Root dir where rendered images are saved.")
    p.add_argument("--iteration",    type=int,  default=DEFAULT_ITERATION,
                   help="Training iteration whose checkpoint to load (-1 = auto-detect latest).")
    p.add_argument("--sh-degree",    type=int,  default=DEFAULT_SH_DEGREE,
                   help="Spherical-harmonics degree used during training.")
    p.add_argument("--white-bg",     action="store_true",
                   help="Use a white background (default: black).")
    p.add_argument("--no-supersample", action="store_true",
                   help="Disable 2x super-sampling (render at native resolution).")
    p.add_argument("--no-redistort", action="store_true",
                   help="Disable SIMPLE_RADIAL output redistortion (ablation/debug only).")
    p.add_argument("--jpeg-quality", type=int, default=JPEG_QUALITY, choices=range(95, 101),
                   metavar="95..100",
                   help="Final JPEG quality; chroma subsampling is always disabled.")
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
        help="Render only the public_set.",
    )
    p.add_argument(
        "--private",
        action="store_true",
        help="Render only the private_set1.",
    )
    p.add_argument("--dry-run",      action="store_true",
                   help="Print what would be rendered without executing.")
    return p.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    args = parse_args()
    
    # Process public/private flags
    if args.public and not args.private:
        args.sets = ["public_set"]
    elif args.private and not args.public:
        args.sets = ["private_set1"]
    elif args.public and args.private:
        args.sets = ["public_set", "private_set1"]

    log.info("=" * 60)
    # Discover all valid scenes
    all_scenes = find_scenes(args.data_root, args.sets)
    if not all_scenes:
        log.error("No valid scenes found under %s.", args.data_root)
        sys.exit(1)

    # Filter by --scenes flag (case-insensitive)
    if args.scenes:
        requested = {s.lower() for s in args.scenes}
        all_scenes = [(sid, sp) for sid, sp in all_scenes if sid.lower() in requested]
        if not all_scenes:
            log.error("None of the requested scenes were found: %s", args.scenes)
            sys.exit(1)

    log.info("Scenes to render: %d", len(all_scenes))
    for sid, _ in all_scenes:
        log.info("  • %s", sid)

    # Pipeline config (no-op debug flags)
    pipe = PipelineConfig()

    # Background colour tensor
    bg_np    = np.array([1, 1, 1] if args.white_bg else [0, 0, 0], dtype=np.float32)
    bg_color = torch.tensor(bg_np, dtype=torch.float32).cuda()

    # Super-sampling factor
    ss_factor = 1 if args.no_supersample else SUPERSAMPLE_FACTOR
    if ss_factor > 1:
        log.info(
            "Super-sampling enabled: rendering at %d× resolution (%dx%d) "
            "and downscaling with LANCZOS.",
            ss_factor, 1320 * ss_factor, 989 * ss_factor,
        )

    # ── Main loop ──────────────────────────────────────────────────────────────
    total_ok   = 0
    total_fail = 0
    missing    = []

    t_pipeline = time.monotonic()

    for scene_id, scene_path in all_scenes:
        ply = find_ply(args.output_root, scene_id, args.iteration)

        if ply is None:
            log.error(
                "No trained PLY found for scene '%s' (iteration=%d). "
                "Run train_pipeline.py first.",
                scene_id, args.iteration,
            )
            missing.append(scene_id)
            continue

        log.info("━" * 56)
        t0 = time.monotonic()

        n_ok, n_fail = render_scene(
            scene_id=scene_id,
            scene_path=scene_path,
            ply_path=ply,
            results_root=args.results_root,
            pipe=pipe,
            bg_color=bg_color,
            sh_degree=args.sh_degree,
            supersample=ss_factor,
            redistort=not args.no_redistort,
            jpeg_quality=args.jpeg_quality,
            dry_run=args.dry_run,
        )

        elapsed = timedelta(seconds=int(time.monotonic() - t0))
        log.info(
            "Scene '%s' done in %s  (ok=%d, fail=%d).",
            scene_id, elapsed, n_ok, n_fail,
        )
        total_ok   += n_ok
        total_fail += n_fail

    # ── Summary ────────────────────────────────────────────────────────────────
    total_time = timedelta(seconds=int(time.monotonic() - t_pipeline))
    log.info("━" * 56)
    log.info("Render pipeline complete in %s.", total_time)
    log.info("  Total rendered OK : %d", total_ok)
    log.info("  Total failed      : %d", total_fail)
    if missing:
        log.warning("  Scenes with no trained model: %s", missing)
        log.warning("  Run train_pipeline.py for those scenes first.")

    if total_fail > 0 or missing:
        sys.exit(1)

    log.info("All renders complete. Run  python pack_submission.py  next.")


if __name__ == "__main__":
    main()
