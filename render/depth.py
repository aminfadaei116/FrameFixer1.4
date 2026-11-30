"""Depth map of a 3DGS render.

gsplat accumulates depth in the same pass as colour, every Gaussian contributing its
view-space z weighted by the alpha that weighted its colour, and the renderer divides by the
accumulated alpha. The result is the expected depth of the visible surface, in metres.

Where nothing was rendered the division is 0 / eps = 0, which is indistinguishable from a
surface pressed against the lens, so depth is always read together with a coverage mask.
"""

from __future__ import annotations

import logging

import numpy as np
from matplotlib import colormaps

from sharp.utils.gsplat import RenderingOutputs

from render.render import ALPHA_THRESHOLD

LOGGER = logging.getLogger(__name__)

# Upper end of the colormap when a view has no covered pixels at all.
FALLBACK_DEPTH_MAX_M = 20.0


def depth_and_mask(
    rendering: RenderingOutputs, alpha_threshold: float = ALPHA_THRESHOLD
) -> tuple[np.ndarray, np.ndarray]:
    """Metric depth (HW float32) and the mask of pixels the cloud actually covers."""
    depth = rendering.depth[0, 0].cpu().numpy()
    covered = rendering.alpha[0, 0].cpu().numpy() >= alpha_threshold
    return depth, covered


def resolve_depth_max(depth: np.ndarray, covered: np.ndarray, requested: float | None = None) -> float:
    """Upper end of the depth scale: `requested` metres, or fitted to this view.

    Fitting takes the 99th percentile of the covered pixels, so a few stray splats far
    behind the scene cannot flatten the whole map. 1.2 fits it on the first view of a scene
    and passes it back in for every later view, so all views of a scene share one scale.
    """
    if requested is not None:
        return float(requested)
    if not covered.any():
        LOGGER.warning(
            "View has no covered pixels; depth scale falls back to %.0f m.", FALLBACK_DEPTH_MAX_M
        )
        return FALLBACK_DEPTH_MAX_M
    return max(float(np.percentile(depth[covered], 99.0)), 1e-3)


def colorize(depth: np.ndarray, covered: np.ndarray, depth_max: float) -> np.ndarray:
    """Turbo-colorized depth as HWC uint8 over [0, depth_max] m, uncovered pixels black.

    This is 1.2's `depth/<stem>.png`: for looking at, not for measuring (see `raw_depth`).
    Same mapping as `sharp.utils.vis.colorize_depth`, but rounded rather than truncated.
    """
    normalized = np.clip(depth / depth_max, 0.0, 1.0)
    colorized = np.round(colormaps["turbo"](normalized)[..., :3] * 255.0).astype(np.uint8)
    colorized[~covered] = 0
    return colorized


def raw_depth(depth: np.ndarray, covered: np.ndarray) -> np.ndarray:
    """Depth in metres as float32 with uncovered pixels set to NaN: 1.2's `depth/<stem>.npy`."""
    raw = depth.astype(np.float32).copy()
    raw[~covered] = np.nan
    return raw
