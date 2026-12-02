"""Stage 2: 3D Gaussians (.ply) -> feature maps, through the source camera and any novel views.

Writes one folder per map and one file per camera view (`source` is the photo's own camera):

    color/<view>.png     the render itself
    alpha/<view>.png     accumulated coverage
    mask/<view>.png      hole mask (white = not covered, dilated)
    depth/<view>.png     turbo-colorized metric depth, + depth/<view>.npy in metres (NaN = hole)
    density/<view>.png   turbo-colorized Gaussian density, + density/colorbar.png
    ADD/<view>.png       R depth, G density, B alpha
    cameras.json         K, each view's camera-to-world, the pivot depth, the depth and density scales

A novel view is `--view NAME TX TY TZ YAW PITCH ROLL` (repeatable): the source camera moved
TX, TY, TZ metres (x right, y down, z forward) and turned YAW, PITCH, ROLL degrees about its
own centre (+yaw turns right, +pitch looks up, +roll tilts right side down). All views share
one depth scale (fitted on the source view) and one density scale, so they compare directly.

`--feedback JUDGE_JSON` adds the view `reshot`: the photographer's better shot from judge/judge.py.
judge/camera.py's feedback_to_camera() turns its camera_move into new extrinsics (where the camera
stands and points, relative to the subject at the pivot) and new intrinsics (the focal length
scaled by its zoom). Every view's intrinsics are written to cameras.json; all others keep the
source lens.

`--orbit DEGREES TURNS BACK FRAMES` adds the views orbit_00, orbit_01, ...: a helical
orbit that circles the line of sight DEGREES off-axis (seen from the depth at the image centre)
TURNS times while pulling back BACK x that depth away from it, looking at it (see orbit_video.py).
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch

# judge/ and render/ live at the repo root, one level up from this script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from judge.camera import feedback_to_camera  # noqa: E402
from render import add, density, depth, render  # noqa: E402  (also puts ml-sharp/src on sys.path)
from sharp.utils.gaussians import load_ply  # noqa: E402
from sharp.utils.io import save_image  # noqa: E402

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
        "--feedback", type=Path, default=None, metavar="JUDGE_JSON",
        help="A judge/judge.py output: adds the view `reshot` through its camera_move.",
    )
    parser.add_argument(
        "--orbit", nargs=4, type=float, default=None,
        metavar=("DEGREES", "TURNS", "BACK", "FRAMES"),
        help="Add FRAMES views on a helical orbit around the pivot (depth at the image centre).",
    )
    parser.add_argument("--device", default="cuda", help="gsplat needs CUDA.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(message)s")

    out = args.output
    cameras = parse_views(args.view)
    gaussians, metadata = load_ply(args.ply)
    gaussians = gaussians.to(torch.device(args.device))
    renderer = render.build_renderer(device=args.device)
    _, K, W, H = render.source_camera(metadata)
    lenses = {}  # intrinsics of the views that do not keep the source lens K

    # Pivot: the depth at the image centre, where the subject usually is (median over the
    # central fifth of the frame). The orbit circles it and stage 3 sizes the scene by it. The
    # median of the whole frame lands on the background when a close subject is small.
    depth_m, covered = depth.depth_and_mask(render.render_view(renderer, gaussians, np.eye(4), K, W, H))
    box = (slice(2 * H // 5, 3 * H // 5), slice(2 * W // 5, 3 * W // 5))
    centre = depth_m[box][covered[box]]
    pivot = float(np.median(centre if centre.size else depth_m[covered]))
    LOGGER.info("Pivot depth %.2f m (whole-frame median %.2f m)", pivot, float(np.median(depth_m[covered])))

    if args.feedback is not None:
        if "reshot" in cameras:
            raise SystemExit("--view name 'reshot' is taken by --feedback")
        K_new, c2w, move = feedback_to_camera(json.loads(args.feedback.read_text()), K, W, H, pivot)
        cameras["reshot"], lenses["reshot"] = c2w, K_new
        LOGGER.info("Re-shot from %s: %s", args.feedback, ", ".join(f"{k} {v:g}" for k, v in move.items()))
        LOGGER.info("  extrinsics: camera at (%.3f, %.3f, %.3f) m, %.1f deg from the source direction",
                    *c2w[:3, 3], np.degrees(np.arccos(np.clip(c2w[2, 2], -1.0, 1.0))))
        LOGGER.info("  intrinsics: focal %.1f -> %.1f px (horizontal FOV %.1f -> %.1f deg)",
                    K[0, 0], K_new[0, 0], *(2 * np.degrees(np.arctan(W / 2 / f)) for f in (K[0, 0], K_new[0, 0])))

    if args.orbit is not None:
        degrees, turns, back, frames = *args.orbit[:3], int(args.orbit[3])
        if not back > -1.0:
            raise SystemExit("--orbit BACK must be above -1, or the camera reaches the pivot")
        for i, c2w in enumerate(render.helical_orbit(pivot, degrees, turns, back, frames)):
            name = f"orbit_{i:02d}"
            if name in cameras:
                raise SystemExit(f"--view name {name!r} clashes with an --orbit frame")
            cameras[name] = c2w
        LOGGER.info("Helical orbit: %d frames, %g deg, %g turns, back %g x %.2f m",
                    frames, degrees, turns, back, pivot)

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

        lens = lenses.get(name, K)

        # Colour, alpha and depth all come out of one render.
        rendering = render.render_view(renderer, gaussians, view, lens, W, H)
        alpha_map = render.alpha_image(rendering)
        save_image(render.color_image(rendering), out / "color" / f"{name}.png")
        save_image(alpha_map, out / "alpha" / f"{name}.png")
        mask, masked = render.hole_mask(alpha_map)
        save_image(mask, out / "mask" / f"{name}.png")

        depth_m, covered = depth.depth_and_mask(rendering)
        depth_max = depth.resolve_depth_max(depth_m, covered, depth_max)
        save_image(depth.colorize(depth_m, covered, depth_max), out / "depth" / f"{name}.png")
        np.save(out / "depth" / f"{name}.npy", depth.raw_depth(depth_m, covered))

        turbo = render.render_view(renderer, turbo_cloud, view, lens, W, H)
        save_image(render.color_image(turbo), out / "density" / f"{name}.png")
        green = render.render_view(renderer, green_cloud, view, lens, W, H)
        add_map, _ = add.pack_add(rendering, green, depth_max)
        save_image(add_map, out / "ADD" / f"{name}.png")
        LOGGER.info("%-16s holes (mask) %5.1f%%", name, 100.0 * masked)

    # Neither scale is stored in the images, so they go here with the cameras.
    (out / "cameras.json").write_text(json.dumps({
        "convention": "OpenCV camera-to-world in the source camera's frame, metres",
        "K": K[:3, :3].tolist(), "width": W, "height": H,  # the source lens
        "intrinsics": {name: lenses.get(name, K)[:3, :3].tolist() for name in cameras},
        "pivot_depth_m": pivot, "depth_max_m": depth_max, "density_log10_range": [low, high],
        "density_unit": density.DENSITY_UNIT,
        "views": {name: c2w.tolist() for name, c2w in cameras.items()},
    }, indent=1))
    LOGGER.info("Wrote %d views to %s", len(cameras), out)


if __name__ == "__main__":
    main()
