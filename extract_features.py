"""Stage 2: 3D Gaussians (.ply) -> feature maps, through the source camera and any novel views.

Writes one folder per map and one file per camera view (`source` is the photo's own camera):

    color/<view>.png     the render itself
    alpha/<view>.png     accumulated coverage
    mask/<view>.png      hole mask (white = not covered, dilated)
    depth/<view>.png     turbo-colorized metric depth, + depth/<view>.npy in metres (NaN = hole)
    density/<view>.png   turbo-colorized Gaussian density, + density/colorbar.png
    ADD/<view>.png       R depth, G density, B alpha
    cameras.json         K, each view's camera-to-world, and the depth and density scales

A novel view is `--view NAME TX TY TZ YAW PITCH ROLL` (repeatable): the source camera moved
TX, TY, TZ metres (x right, y down, z forward) and turned YAW, PITCH, ROLL degrees about its
own centre (+yaw turns right, +pitch looks up, +roll tilts right side down). All views share
one depth scale (fitted on the source view) and one density scale, so they compare directly.

`--orbit DEGREES TURNS FORWARD FRAMES` adds the views orbit_00, orbit_01, ...: a helical
orbit that circles the line of sight DEGREES off-axis (seen from the scene's median depth)
TURNS times while moving FORWARD x that depth toward it, looking at it (see orbit_video.py).
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from render import add, density, depth, render  # also puts ml-sharp/src on sys.path
from sharp.utils.gaussians import load_ply
from sharp.utils.io import save_image

LOGGER = logging.getLogger("extract_features")


def parse_views(raw: list[list[str]]) -> dict[str, np.ndarray]:
    """{name: camera-to-world}, `source` first, from the `--view` arguments."""
    cameras = {"source": np.eye(4)}
    for name, *numbers in raw:
        if name in cameras:
            raise SystemExit(f"--view name {name!r} is used twice or is the reserved 'source'")
        try:
            cameras[name] = render.offset_camera(*(float(n) for n in numbers))
        except ValueError:
            raise SystemExit(f"--view {name}: TX TY TZ YAW PITCH ROLL must be numbers, got {numbers}")
    return cameras


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ply", type=Path, required=True, help="Gaussians from stage 1.")
    parser.add_argument("--output", type=Path, required=True, help="Folder for the maps.")
    parser.add_argument(
        "--view", nargs=7, action="append", default=[],
        metavar=("NAME", "TX", "TY", "TZ", "YAW", "PITCH", "ROLL"),
        help="A novel view: metres and degrees relative to the source camera. Repeatable.",
    )
    parser.add_argument(
        "--orbit", nargs=4, type=float, default=None,
        metavar=("DEGREES", "TURNS", "FORWARD", "FRAMES"),
        help="Add FRAMES views on a helical orbit around the scene's median depth.",
    )
    parser.add_argument("--device", default="cuda", help="gsplat needs CUDA.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(message)s")

    out = args.output
    cameras = parse_views(args.view)
    gaussians, metadata = load_ply(args.ply)
    gaussians = gaussians.to(torch.device(args.device))
    renderer = render.build_renderer(device=args.device)
    _, K, W, H = render.source_camera(metadata)  # novel views keep the source lens

    if args.orbit is not None:
        # Pivot: the median covered depth of the source view, the same d stage 3 scales by.
        degrees, turns, forward, frames = *args.orbit[:3], int(args.orbit[3])
        if not forward < 1.0:
            raise SystemExit("--orbit FORWARD must be below 1, or the camera reaches the pivot")
        source = render.render_view(renderer, gaussians, np.eye(4), K, W, H)
        depth_m, covered = depth.depth_and_mask(source)
        pivot = float(np.median(depth_m[covered]))
        for i, c2w in enumerate(render.helical_orbit(pivot, degrees, turns, forward, frames)):
            name = f"orbit_{i:02d}"
            if name in cameras:
                raise SystemExit(f"--view name {name!r} clashes with an --orbit frame")
            cameras[name] = c2w
        LOGGER.info("Helical orbit: %d frames, %g deg, %g turns, forward %g x %.2f m",
                    frames, degrees, turns, forward, pivot)

    # Density belongs to the cloud: compute once, then render the cloud recoloured by it.
    d = density.volumetric_density(gaussians)
    low, high = density.log_density_range(d)
    normalized = density.normalize_density(d, low, high)
    turbo_cloud = density.recolor(gaussians, density.turbo_colors(normalized))
    green_cloud = density.recolor(gaussians, density.green_colors(normalized))
    density.write_colorbar(low, high, out / "density" / "colorbar.png")

    depth_max = None  # fitted on the source view, then shared by every view
    for name, c2w in cameras.items():
        view = render.view_matrix(np.eye(4), c2w, 1.0)

        # Colour, alpha and depth all come out of one render.
        rendering = render.render_view(renderer, gaussians, view, K, W, H)
        alpha_map = render.alpha_image(rendering)
        save_image(render.color_image(rendering), out / "color" / f"{name}.png")
        save_image(alpha_map, out / "alpha" / f"{name}.png")
        mask, masked = render.hole_mask(alpha_map)
        save_image(mask, out / "mask" / f"{name}.png")

        depth_m, covered = depth.depth_and_mask(rendering)
        depth_max = depth.resolve_depth_max(depth_m, covered, depth_max)
        save_image(depth.colorize(depth_m, covered, depth_max), out / "depth" / f"{name}.png")
        np.save(out / "depth" / f"{name}.npy", depth.raw_depth(depth_m, covered))

        turbo = render.render_view(renderer, turbo_cloud, view, K, W, H)
        save_image(render.color_image(turbo), out / "density" / f"{name}.png")
        green = render.render_view(renderer, green_cloud, view, K, W, H)
        add_map, _ = add.pack_add(rendering, green, depth_max)
        save_image(add_map, out / "ADD" / f"{name}.png")
        LOGGER.info("%-16s holes (mask) %5.1f%%", name, 100.0 * masked)

    # Neither scale is stored in the images, so they go here with the cameras.
    (out / "cameras.json").write_text(json.dumps({
        "convention": "OpenCV camera-to-world in the source camera's frame, metres",
        "K": K[:3, :3].tolist(), "width": W, "height": H,
        "depth_max_m": depth_max, "density_log10_range": [low, high],
        "density_unit": density.DENSITY_UNIT,
        "views": {name: c2w.tolist() for name, c2w in cameras.items()},
    }, indent=1))
    LOGGER.info("Wrote %d views to %s", len(cameras), out)


if __name__ == "__main__":
    main()
