"""The ADD map: depth, density and alpha of one view packed into one RGB uint8 image.

    R  depth    255 * (1 - min(z / depth_max, 1)), 0 where coverage < threshold. Bright = close.
    G  density  normalised log10 opacity mass per m^3 (`density.green_colors` render)
    B  alpha    accumulated coverage * 255

This is 1.2's `ADD/<ref>/<target>.png`, the guidance map of its training set. R and G are
relative: depth_max and the density range are fitted per scene and are not stored in the
image, so keep them (return value here, `density.log_density_range` there) if the values
have to be compared across scenes. R = 0 means either a hole or a surface beyond depth_max;
B tells the two apart.
"""

from __future__ import annotations

import numpy as np

from sharp.utils.gsplat import RenderingOutputs

from render import density as density_utils
from render import depth as depth_utils
from render.render import ALPHA_THRESHOLD


def pack_add(
    rendering: RenderingOutputs,
    density_rendering: RenderingOutputs,
    depth_max: float | None = None,
    alpha_threshold: float = ALPHA_THRESHOLD,
) -> tuple[np.ndarray, float]:
    """Pack one view into HWC uint8 (R depth, G density, B alpha); return it and depth_max.

    `rendering` is the normal render of the cloud, `density_rendering` the same camera
    through the cloud recoloured by `density.green_colors`. `depth_max=None` fits it on this
    view (99th percentile of covered depth); pass the returned value back in for the next
    views to keep them on one scale, as 1.2 does within a scene.
    """
    depth, covered = depth_utils.depth_and_mask(rendering, alpha_threshold)
    depth_max = depth_utils.resolve_depth_max(depth, covered, depth_max)
    depth_norm = 1.0 - np.clip(depth / depth_max, 0.0, 1.0)
    depth_norm[~covered] = 0.0
    depth_uint8 = np.round(depth_norm * 255.0).astype(np.uint8)

    density_uint8 = density_utils.density_g(density_rendering)

    alpha = rendering.alpha[0, 0].clamp(0.0, 1.0).cpu().numpy()
    alpha_uint8 = np.round(alpha * 255.0).astype(np.uint8)

    return np.stack([depth_uint8, density_uint8, alpha_uint8], axis=-1), depth_max
