"""Extreme camera sweeps: the `--view` arguments for utils/extract_features.py, one per frame.

Each sweep starts at the photo's camera and moves in one direction, in STEPS frames, out to its
extreme. The camera always looks at the pivot, the depth at the image centre (pivot_depth_m in a
cameras.json written by extract_features.py), and never rolls:

    right / left     walk around the pivot to the photographer's right / left, up to ORBIT degrees
    up / down        rise above it and look down on it / sink below it and look up, up to ELEVATION deg
    zoom_out         step back from it, to FAR x the pivot depth
    zoom_in          step toward it, to NEAR x the pivot depth

Only the camera moves: the lens stays the photo's. Angles are spaced evenly. Distances are spaced
geometrically, so the subject's size changes by the same factor at every step. Frame <direction>_XX
is step XX of STEPS (01 = the smallest move, STEPS = the extreme).

Writes one line per frame, `NAME TX TY TZ YAW PITCH ROLL`: the arguments of one --view. The camera on
a sphere around the pivot, orbit o and elevation e (judge/camera.py's convention), sits at
pivot + distance * (sin o cos e, -sin e, -cos o cos e) and looks back at it with yaw -o, pitch -e.
"""

import argparse
import json
from pathlib import Path

import numpy as np

DIRECTIONS = ("right", "left", "up", "down", "zoom_out", "zoom_in")


def sweep(direction: str, t: float, args: argparse.Namespace) -> tuple[float, float, float]:
    """(orbit_deg, elevation_deg, distance / pivot depth) a fraction t of the way to the extreme."""
    return {
        "right": (t * args.orbit, 0.0, 1.0),
        "left": (-t * args.orbit, 0.0, 1.0),
        "up": (0.0, t * args.elevation, 1.0),
        "down": (0.0, -t * args.elevation, 1.0),
        "zoom_out": (0.0, 0.0, args.far**t),
        "zoom_in": (0.0, 0.0, args.near**t),
    }[direction]


def view(pivot: float, orbit: float, elevation: float, distance: float) -> tuple[float, ...]:
    """(TX, TY, TZ, YAW, PITCH, ROLL) of a camera on the sphere around the pivot, looking at it."""
    o, e = np.radians(orbit), np.radians(elevation)
    eye = np.array([0.0, 0.0, pivot]) + pivot * distance * np.array(
        [np.sin(o) * np.cos(e), -np.sin(e), -np.cos(o) * np.cos(e)]
    )
    # +yaw turns right and +pitch looks up (render.offset_camera), so looking back at the pivot
    # undoes the walk: yaw -orbit, pitch -elevation.
    return (*eye, -orbit, -elevation, 0.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cameras", type=Path, required=True,
                        help="A cameras.json from utils/extract_features.py: its pivot_depth_m is the pivot.")
    parser.add_argument("--output", type=Path, required=True, help="Text file for the --view lines.")
    parser.add_argument("--directions", nargs="+", choices=DIRECTIONS, default=list(DIRECTIONS))
    parser.add_argument("--steps", type=int, default=5, help="Frames per direction.")
    parser.add_argument("--orbit", type=float, default=60.0, help="Extreme of right / left, degrees.")
    parser.add_argument("--elevation", type=float, default=45.0, help="Extreme of up / down, degrees.")
    parser.add_argument("--far", type=float, default=3.0, help="Extreme of zoom_out, x the pivot depth.")
    parser.add_argument("--near", type=float, default=0.3, help="Extreme of zoom_in, x the pivot depth.")
    args = parser.parse_args()

    if args.steps < 1:
        raise SystemExit("--steps must be at least 1")
    if not 0.0 <= args.elevation <= 90.0:
        raise SystemExit("--elevation must be in [0, 90] degrees: past 90 the camera turns upside down")
    if not 0.0 < args.near < 1.0 < args.far:
        raise SystemExit("--near must be in (0, 1) and --far above 1: they are distances / the pivot depth")

    pivot = float(json.loads(args.cameras.read_text())["pivot_depth_m"])
    lines = []
    for direction in dict.fromkeys(args.directions):  # each direction once, in the given order
        for step in range(1, args.steps + 1):
            orbit, elevation, distance = sweep(direction, step / args.steps, args)
            numbers = " ".join(f"{n:.6f}" for n in view(pivot, orbit, elevation, distance))
            lines.append(f"{direction}_{step:02d} {numbers}")
        print(f"{direction:>8}: {args.steps} steps to orbit {orbit:+g} deg, elevation {elevation:+g} deg, "
              f"distance {distance:g} x {pivot:.2f} m")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n")
    print(f"Wrote {len(lines)} views to {args.output}")


if __name__ == "__main__":
    main()
