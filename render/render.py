"""Cameras, the gsplat rasterizer, and the maps read straight off one render.

A render is one call to SHARP's `GSplatRenderer`, which wraps `gsplat.rasterization` in
"RGB+D" mode: colour, alpha-weighted depth and accumulated alpha come out of the same pass.
The renderer composites against black, converts linearRGB to sRGB on the way out, and
divides the depth by alpha so it reads as metres.

Colour space: SHARP's predictor emits linearRGB and `load_ply` always hands back linearRGB
(it converts an sRGB file on load), so the renderer is built for linearRGB either way.
Building it for sRGB instead gamma-shifts every image.

Camera conventions (OpenCV: x right, y down, z forward):
  * The Gaussians live in the frame of the camera they were reconstructed from, in metres.
    Rendering through that camera is the identity view (`source_camera`).
  * A free novel view is the source camera moved and turned (`offset_camera`), reached with
    `view_matrix(np.eye(4), c2w, 1.0)`.
  * Another camera of a posed capture (nerfstudio `transforms.json`, OpenGL axes) is reached
    with `view_matrix(c2w_source, c2w_target, pose_scale)`: the world frame cancels, and
    `pose_scale` (metres per pose unit) scales the baseline only, never the rotation.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image, ImageFilter
from scipy.spatial.transform import Rotation

from sharp.utils.gaussians import Gaussians3D, SceneMetaData
from sharp.utils.gsplat import GSplatRenderer, RenderingOutputs

# nerfstudio stores poses in the OpenGL frame (x right, y up, z back); SHARP and gsplat
# want OpenCV (x right, y down, z forward).
GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])

# Coverage below which a pixel counts as a hole. 1.2 uses 0.5 for every map that needs it
# (depth mask, uncovered fraction, inpainting mask), so they all agree on what a hole is.
ALPHA_THRESHOLD = 0.5


# --------------------------------------------------------------------------------------
# Cameras
# --------------------------------------------------------------------------------------


def source_camera(metadata: SceneMetaData) -> tuple[np.ndarray, np.ndarray, int, int]:
    """The camera the cloud was reconstructed from: (view, intrinsics, width, height).

    The view is the identity because SHARP leaves the Gaussians in that camera's frame. The
    intrinsics are the ones `sharp render` uses for the same .ply: the stored focal length
    on both axes and the principal point at the pixel centre.
    """
    width, height = metadata.resolution_px
    focal = float(metadata.focal_length_px)
    intrinsics = np.eye(4)
    intrinsics[0, 0] = focal
    intrinsics[1, 1] = focal
    intrinsics[0, 2] = (width - 1) / 2.0
    intrinsics[1, 2] = (height - 1) / 2.0
    return np.eye(4), intrinsics, int(width), int(height)


def offset_camera(
    tx: float, ty: float, tz: float, yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0
) -> np.ndarray:
    """Camera-to-world of the source camera moved by (tx, ty, tz) and turned by the angles.

    The world is the source camera's frame, so (tx, ty, tz) is where the new camera sits, in
    metres: +x right, +y down, +z forward. The angles, in degrees, turn it about its own
    centre in the order yaw, pitch, roll: +yaw turns right, +pitch looks up, +roll tilts
    its right side down.
    """
    c2w = np.eye(4)
    c2w[:3, :3] = Rotation.from_euler("YXZ", [yaw, pitch, roll], degrees=True).as_matrix()
    c2w[:3, 3] = (tx, ty, tz)
    return c2w


def helical_orbit(
    pivot_depth: float, degrees: float, turns: float, back: float, frames: int
) -> list[np.ndarray]:
    """Camera-to-worlds of a helix around the source camera's line of sight, pulling back.

    The pivot sits `pivot_depth` metres straight ahead of the source camera. The camera
    circles the line of sight `turns` times, at the radius that puts it `degrees` off-axis
    as seen from the pivot, while moving `back` x pivot_depth away from it (zooming out).
    It always looks at the pivot, with no roll. The circle starts right of the source
    camera and runs right -> down -> left -> up.
    """
    pivot = np.array([0.0, 0.0, pivot_depth])
    radius = pivot_depth * np.tan(np.radians(degrees))
    cameras = []
    for t in np.linspace(0.0, 1.0, frames):
        angle = 2.0 * np.pi * turns * t
        eye = np.array([radius * np.cos(angle), radius * np.sin(angle), -back * pivot_depth * t])
        z = (pivot - eye) / np.linalg.norm(pivot - eye)  # looking at the pivot
        x = np.cross([0.0, 1.0, 0.0], z)                 # level: right axis stays horizontal
        x /= np.linalg.norm(x)
        c2w = np.eye(4)
        c2w[:3, :3] = np.stack([x, np.cross(z, x), z], axis=1)
        c2w[:3, 3] = eye
        cameras.append(c2w)
    return cameras


def camera_to_world(frame: dict) -> np.ndarray:
    """Camera-to-world of one `transforms.json` frame, converted from OpenGL to OpenCV axes."""
    return np.asarray(frame["transform_matrix"], dtype=np.float64) @ GL_TO_CV


def view_matrix(c2w_source: np.ndarray, c2w_target: np.ndarray, pose_scale: float) -> np.ndarray:
    """World-to-camera of the target, for Gaussians that sit in the source camera's frame.

    `pose_scale` converts the poses' length unit (COLMAP's is arbitrary) into SHARP's
    metres. It touches only the baseline, never the rotation.
    """
    view = np.linalg.inv(c2w_target) @ c2w_source
    view[:3, 3] *= pose_scale
    return view


def intrinsics_matrix(transforms: dict, frame: dict, width: int, height: int) -> np.ndarray:
    """Pinhole intrinsics of one `transforms.json` frame, rescaled to (width, height).

    Per-frame entries win over the global ones. The OPENCV distortion coefficients of the
    DL3DV captures are ~1e-3 and are ignored.
    """

    def get(key: str, default: float | None = None) -> float:
        value = frame.get(key, transforms.get(key, default))
        if value is None:
            raise KeyError(f"transforms.json is missing intrinsic {key!r}.")
        return float(value)

    full_width, full_height = get("w"), get("h")
    scale_x, scale_y = width / full_width, height / full_height

    intrinsics = np.eye(4)
    intrinsics[0, 0] = get("fl_x") * scale_x
    intrinsics[1, 1] = get("fl_y", get("fl_x")) * scale_y
    intrinsics[0, 2] = get("cx", full_width / 2.0) * scale_x
    intrinsics[1, 2] = get("cy", full_height / 2.0) * scale_y
    return intrinsics


# --------------------------------------------------------------------------------------
# Rasterization
# --------------------------------------------------------------------------------------


def build_renderer(
    color_space: str = "linearRGB", background: str = "black", device: str | torch.device = "cuda"
) -> GSplatRenderer:
    """The rasterizer. Build it once and reuse it: it holds no per-cloud state."""
    return GSplatRenderer(color_space=color_space, background_color=background).to(device)


def render_view(
    renderer: GSplatRenderer,
    gaussians: Gaussians3D,
    view: np.ndarray,
    intrinsics: np.ndarray,
    width: int,
    height: int,
) -> RenderingOutputs:
    """Rasterize the Gaussians through one camera, on the device the Gaussians are on.

    Returns `color` (1, 3, H, W) sRGB, not clamped; `depth` (1, 1, H, W) in metres, 0 where
    nothing rendered; `alpha` (1, 1, H, W) in [0, 1].
    """
    device = gaussians.mean_vectors.device
    extrinsics_pt = torch.from_numpy(view).float()[None].to(device)
    intrinsics_pt = torch.from_numpy(intrinsics).float()[None].to(device)
    with torch.no_grad():
        return renderer(gaussians, extrinsics_pt, intrinsics_pt, width, height)


# --------------------------------------------------------------------------------------
# Maps read off one render
# --------------------------------------------------------------------------------------


def color_image(rendering: RenderingOutputs) -> np.ndarray:
    """The novel view as HWC uint8 sRGB. The renderer does not clamp, so it is done here."""
    color = rendering.color[0].clamp(0.0, 1.0).permute(1, 2, 0).cpu()
    return (color * 255.0).round().to(torch.uint8).numpy()


def alpha_image(rendering: RenderingOutputs) -> np.ndarray:
    """Accumulated alpha (coverage) as HW uint8: 255 where the splats fully cover a pixel.

    Rounded, not truncated: gsplat stops compositing at 0.9999 coverage, which truncation
    would store as 254. Every uint8 map in this package rounds the same way.
    """
    alpha = rendering.alpha[0, 0].clamp(0.0, 1.0).cpu().numpy()
    return np.round(alpha * 255.0).astype(np.uint8)


def uncovered_fraction(rendering: RenderingOutputs, threshold: float = ALPHA_THRESHOLD) -> float:
    """Share of the frame below `threshold` coverage: how much of the view is a hole."""
    alpha = rendering.alpha[0, 0].clamp(0.0, 1.0).cpu().numpy()
    return float((alpha < threshold).mean())


def hole_mask(
    alpha_map: np.ndarray,
    threshold: float = ALPHA_THRESHOLD,
    dilate: int = 4,
    blur: float = 0.0,
) -> tuple[np.ndarray, float]:
    """The inpainting mask 1.2's Flux stage builds from `alpha_image`; return it and the
    fraction of the frame it covers.

    Inpainting pipelines repaint where the mask is *white*, while alpha is *coverage*, so
    the mask is alpha thresholded and inverted. The dilation is not cosmetic: the last
    covered pixels around a hole are drawn by splats stretched along a grazing surface, so a
    few pixels of smear survive just outside it and ring every fill unless the mask grows to
    take them in. The fraction is counted before the optional feather, while the mask is
    still strictly two-valued.
    """
    cutoff = threshold * 255.0
    mask = Image.fromarray(alpha_map).convert("L").point(lambda value: 255 if value < cutoff else 0)
    if dilate > 0:
        # MaxFilter wants an odd window, and its radius is what `dilate` names.
        mask = mask.filter(ImageFilter.MaxFilter(2 * dilate + 1))
    masked = mask.histogram()[255] / float(mask.width * mask.height)
    if blur > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(blur))
    return np.asarray(mask), masked
