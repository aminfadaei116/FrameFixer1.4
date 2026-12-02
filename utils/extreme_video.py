"""Extreme video: every sweep of an extreme.sh run, with what the editor saw and what it made.

The sweeps are the views <direction>_XX of <run>/features/cameras.json (utils/extreme_views.py). Each
video frame is the same 2x2 grid as orbit.mp4:
    render     <run>/features/color/<view>.png   the splat from that camera, holes black
    density    <run>/features/ADD/<view>.png     its G channel alone, in grey: the only one the model reads
    reference  <run>/gaussians/<name>.png        the 960x540 photo, the model's reference
    edited     <run>/edited/<view>.png           the FLUX.2 output
Every direction plays in turn, from the photo's own camera (step 0, `source`, with the photo in place
of an edit) out to its extreme and back, into <run>/extreme.mp4.

<run>/extreme.jpg is a contact sheet of the same frames: two rows per direction (render, edited),
one column per step, at a third of the size.

Each label gives where the camera is, read back from cameras.json: its orbit around the pivot
(+ = right), its elevation (+ = above, looking down) and its distance / the pivot depth.
"""

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def density(add_path: Path) -> Image.Image:
    """The ADD image's G channel (density) as a grey RGB tile; R depth and B alpha are dropped."""
    with Image.open(add_path) as add:
        return add.convert("RGB").split()[1].convert("RGB")


def describe(c2w: np.ndarray, pivot: float) -> str:
    """Where the camera sits relative to the pivot, leaving out what did not change."""
    v = c2w[:3, 3] - np.array([0.0, 0.0, pivot])
    distance = np.linalg.norm(v) / pivot
    orbit = np.degrees(np.arctan2(v[0], -v[2]))
    elevation = np.degrees(np.arcsin(np.clip(-v[1] / np.linalg.norm(v), -1.0, 1.0)))
    parts = []
    if round(orbit):
        parts.append(f"orbit {orbit:+.0f} deg")
    if round(elevation):
        parts.append(f"elevation {elevation:+.0f} deg")
    if abs(distance - 1.0) >= 0.005:
        parts.append(f"distance {distance:.2f}x")
    return ", ".join(parts) or "photo camera"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True, help="A run folder, experiment/<date_time>_extreme.")
    parser.add_argument("--fps", type=float, default=4.0)
    args = parser.parse_args()

    cameras = json.loads((args.run / "features" / "cameras.json").read_text())
    pivot = float(cameras["pivot_depth_m"])
    sweeps: dict[str, list[str]] = {}  # direction -> its views, in the order extreme_views.py wrote them
    for name in cameras["views"]:
        if name != "source":
            sweeps.setdefault(name.rsplit("_", 1)[0], []).append(name)
    if not sweeps:
        raise SystemExit(f"{args.run} has no novel views: run extreme.sh, or utils/extract_features.py with --view")
    references = sorted((args.run / "gaussians").glob("*.png"))
    if len(references) != 1:
        raise SystemExit(f"expected one reference photo in {args.run / 'gaussians'}, found {len(references)}")
    reference = Image.open(references[0]).convert("RGB")
    w, h = reference.size

    def tiles(name: str) -> tuple[str, Image.Image, Image.Image, Image.Image]:
        """(label, render, density, edited) of one view; for `source`, the photo stands in for an edit."""
        label = f"{name}: {describe(np.array(cameras['views'][name]), pivot)}"
        render = Image.open(args.run / "features" / "color" / f"{name}.png").convert("RGB")
        add = density(args.run / "features" / "ADD" / f"{name}.png")
        if name == "source":
            return label, render, add, reference
        edited_path = args.run / "edited" / f"{name}.png"
        if not edited_path.is_file():
            raise SystemExit(f"{edited_path} is missing: run the editor (stage 3) first")
        return label, render, add, Image.open(edited_path).convert("RGB")

    # The video: per direction, source -> extreme -> back, then the next direction.
    font = ImageFont.load_default(size=28)
    frames = []
    for direction, names in sweeps.items():
        for name in ["source", *names, *names[-2::-1]]:
            label, render, add, edited = tiles(name)
            grid = Image.new("RGB", (2 * w, 2 * h))
            draw = ImageDraw.Draw(grid)
            for i, (text, tile) in enumerate([
                (f"render  {label}", render),
                ("density  (ADD G, what the model reads)", add),
                ("reference photo", reference),
                ("edited (FLUX.2)" if name != "source" else "photo (step 0, not edited)", edited),
            ]):
                x, y = (i % 2) * w, (i // 2) * h
                grid.paste(tile, (x, y))
                draw.text((x + 12, y + 8), text, font=font, fill="white", stroke_width=2, stroke_fill="black")
            frames.append(np.asarray(grid))
    # macro_block_size=2: keep the 1920x1080 grid as it is (h264 only needs even sizes).
    imageio.mimwrite(args.run / "extreme.mp4", frames, fps=args.fps, macro_block_size=2)
    print(f"Wrote {args.run / 'extreme.mp4'}: {len(sweeps)} directions, {len(frames)} video frames")

    # The contact sheet: per direction a render row and an edited row; step 0 is the photo's camera.
    small = ImageFont.load_default(size=16)
    tw, th = w // 3, h // 3
    columns = 1 + max(len(names) for names in sweeps.values())
    sheet = Image.new("RGB", (columns * tw, 2 * len(sweeps) * th))
    draw = ImageDraw.Draw(sheet)
    for row, (direction, names) in enumerate(sweeps.items()):
        for col, name in enumerate(["source", *names]):
            label, render, _, edited = tiles(name)
            for k, (kind, tile) in enumerate([("render", render), ("edited", edited)]):
                x, y = col * tw, (2 * row + k) * th
                sheet.paste(tile.resize((tw, th), Image.LANCZOS), (x, y))
                text = f"{direction} {kind}\n{label}" if col == 0 else label.split(": ", 1)[1]
                draw.text((x + 6, y + 4), text, font=small, fill="white", stroke_width=2, stroke_fill="black")
    sheet.save(args.run / "extreme.jpg", quality=90)
    print(f"Wrote {args.run / 'extreme.jpg'}: {len(sweeps)} directions x {columns} steps")


if __name__ == "__main__":
    main()
