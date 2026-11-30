"""Density of a 3DGS cloud: where the reconstruction concentrated its opacity.

This is *not* the count of Gaussians. SHARP unprojects a fixed pixel grid of splats through
the predicted depth, so neighbour spacing grows with z and a count-based density mostly
measures depth. What is computed here is the density of the Gaussian field itself, the summed
opacity mass per cubic metre at each splat's centre:

    rho(x) = SUM_j  alpha_j * (2 pi)^-3/2 * (s_j1 s_j2 s_j3)^-1 * exp(-1/2 m_j(x)^2)

Each kernel is normalised to unit integral, so a big transparent splat contributes less per
cubic metre than a small opaque one. The sum is truncated to each splat's `knn` nearest
neighbours, which is essentially exact because the normalised kernel decays fast.

Density spans orders of magnitude, so it is mapped on log10 and clipped to a percentile
range. That range is not recoverable from an image, which is why 1.2 pins it (fitted once,
passed back in) whenever several renders have to be read on one scale.

The density belongs to the cloud, not to a camera, and costs a k-d tree over ~1e6 splats, so
it is computed once per cloud. Each map is then the cloud recoloured by it and rasterized
like any other render, through as many views as wanted:
  * turbo map (1.2's `density/<stem>.png` + `density/colorbar.png`): `turbo_colors`
  * ADD green channel (1.2's `ADD/<stem>.png`, G):                     `green_colors`
Both force every splat opaque for that render, so a pixel shows the colour of the surface in
front rather than a blend that darkens toward the background wherever coverage is partial.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from sharp.utils import color_space as cs_utils  # noqa: E402
from sharp.utils.gaussians import Gaussians3D, compose_covariance_matrices  # noqa: E402
from sharp.utils.gsplat import RenderingOutputs  # noqa: E402

LOGGER = logging.getLogger(__name__)

# Smallest Gaussian scale trusted, in metres. A singular covariance would blow up when
# inverted, and SHARP happily stacks several splats on one ray.
MIN_SCALE_M = 1e-6
# Worker threads for the knn query. scipy reads `workers=-1` as "every core", which on a
# 240-core host spawns ~250 threads that contend on the mmap lock and never return. The gain
# flattens out far below that, so the count is capped and left tunable.
KNN_WORKERS = int(os.environ.get("FRAMEFIXER_KNN_WORKERS", "16"))
# Floor applied before log10 so an all-zero neighbourhood cannot produce -inf.
MIN_DENSITY = 1e-30
DENSITY_UNIT = "opacity / m^3"


# --------------------------------------------------------------------------------------
# Estimation (once per cloud)
# --------------------------------------------------------------------------------------


def nearest_neighbours(means: np.ndarray, knn: int) -> np.ndarray:
    """Indices of the knn nearest Gaussians, column 0 being the query itself."""
    LOGGER.info("Building k-d tree over %d Gaussians (%d query workers)...", len(means), KNN_WORKERS)
    tree = cKDTree(means)
    _, indices = tree.query(means, k=knn + 1, workers=KNN_WORKERS)
    return indices.astype(np.int64)


@torch.no_grad()
def volumetric_density(
    gaussians: Gaussians3D,
    knn: int = 32,
    chunk_size: int = 32768,
    device: torch.device | None = None,
) -> np.ndarray:
    """Summed opacity mass per cubic metre at each splat's centre, shape (N,), float64."""
    device = device or gaussians.mean_vectors.device

    means = gaussians.mean_vectors[0].to(device)
    scales = gaussians.singular_values[0].to(device).clamp_min(MIN_SCALE_M)
    opacities = gaussians.opacities[0].to(device)
    quaternions = gaussians.quaternions[0].to(device)

    neighbour_indices = nearest_neighbours(means.cpu().numpy().astype(np.float64), knn)

    # Invert in fp64: the scales span microns to metres, and the squared ratios on the
    # diagonal of the inverse overflow fp32's precision long before its range.
    covariances = compose_covariance_matrices(quaternions, scales)
    inverse_covariances = torch.linalg.inv(covariances.double()).float()

    # (2 pi)^-3/2 / sqrt(det Sigma), and det Sigma is exactly (s1 s2 s3)^2.
    weights = opacities * ((2.0 * np.pi) ** -1.5 / scales.prod(dim=-1))

    num_gaussians = means.shape[0]
    density = torch.empty(num_gaussians, dtype=torch.float32, device=device)
    # The neighbour list stays on the host; only the chunk in flight goes to the device,
    # which keeps the (chunk, k, 3, 3) gather of inverse covariances small.
    indices_cpu = torch.from_numpy(neighbour_indices)

    LOGGER.info("Summing %d neighbouring kernels per Gaussian...", knn)
    for start in range(0, num_gaussians, chunk_size):
        stop = min(start + chunk_size, num_gaussians)
        indices = indices_cpu[start:stop].to(device)

        offsets = means[start:stop, None, :] - means[indices]  # (chunk, k, 3)
        mahalanobis = torch.einsum("cka,ckab,ckb->ck", offsets, inverse_covariances[indices], offsets)
        contributions = weights[indices] * torch.exp(-0.5 * mahalanobis.clamp_min(0.0))
        density[start:stop] = contributions.sum(dim=-1)

    density = torch.nan_to_num(density, nan=0.0, posinf=0.0, neginf=0.0)
    return density.cpu().numpy().astype(np.float64)


# --------------------------------------------------------------------------------------
# Scale and colours
# --------------------------------------------------------------------------------------


def log_density_range(
    density: np.ndarray, percentiles: tuple[float, float] = (1.0, 99.0)
) -> tuple[float, float]:
    """log10 bounds the colours are mapped between: the given percentiles of this cloud.

    Pass the result back into `normalize_density` for other clouds to put them on the same
    scale (1.2 fits it on a scene's first reference and reuses it for the rest of the scene).
    """
    log_density = np.log10(np.maximum(density, MIN_DENSITY))
    low, high = (float(value) for value in np.percentile(log_density, percentiles))
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        LOGGER.warning("Degenerate density range [%r, %r]; falling back to +-0.5.", low, high)
        low, high = low - 0.5, low + 0.5
    return low, high


def normalize_density(density: np.ndarray, low: float, high: float) -> np.ndarray:
    """Density on log10, mapped so `low` -> 0 and `high` -> 1, clipped to [0, 1]."""
    log_density = np.log10(np.maximum(density, MIN_DENSITY))
    return np.clip((log_density - low) / (high - low), 0.0, 1.0)


def turbo_colors(normalized: np.ndarray, colormap: str = "turbo") -> np.ndarray:
    """(N, 3) sRGB colours for the turbo density map: blue = sparse, red = dense."""
    return plt.get_cmap(colormap)(normalized)[:, :3].astype(np.float32)


def green_colors(normalized: np.ndarray) -> np.ndarray:
    """(N, 3) sRGB colours (0, density, 0) for the ADD map's green channel."""
    colors = np.zeros((len(normalized), 3), dtype=np.float32)
    colors[:, 1] = normalized.astype(np.float32)
    return colors


def recolor(gaussians: Gaussians3D, colors_srgb: np.ndarray, opaque: bool = True) -> Gaussians3D:
    """The cloud with its colours swapped for `colors_srgb`, ready to rasterize.

    The colours go in as linearRGB because the renderer (built for linearRGB) converts back
    to sRGB on the way out, so the render shows the exact value rather than a gamma-shifted
    one. `opaque` forces every splat to opacity 1 for this render only.
    """
    colors = torch.from_numpy(colors_srgb).float()
    colors_linear = cs_utils.sRGB2linearRGB(colors).view(1, -1, 3)
    recolored = gaussians._replace(colors=colors_linear.to(gaussians.colors.device))
    if opaque:
        recolored = recolored._replace(opacities=torch.ones_like(gaussians.opacities))
    return recolored


# --------------------------------------------------------------------------------------
# Maps
# --------------------------------------------------------------------------------------


def density_g(density_rendering: RenderingOutputs) -> np.ndarray:
    """The ADD green channel as HW uint8, from a render of the `green_colors` cloud."""
    green = density_rendering.color[0, 1].clamp(0.0, 1.0).cpu().numpy()
    return np.round(green * 255.0).astype(np.uint8)


def write_colorbar(low: float, high: float, path: Path, colormap: str = "turbo") -> None:
    """The legend of the turbo map: which colour means which density, in real units."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(figsize=(7.0, 1.5), dpi=150)
    gradient = np.linspace(0.0, 1.0, 512)[None, :]
    axes.imshow(gradient, aspect="auto", cmap=colormap, extent=(low, high, 0.0, 1.0))

    ticks = np.linspace(low, high, 6)
    axes.set_xticks(ticks)
    axes.set_xticklabels([f"{10.0**tick:.3g}" for tick in ticks], fontsize=8)
    axes.set_yticks([])
    axes.set_xlabel(f"density [{DENSITY_UNIT}]  (log scale, clipped)", fontsize=9)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)
