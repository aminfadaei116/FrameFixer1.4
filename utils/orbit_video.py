"""Orbit video: every orbit frame of a run, with everything the editor saw and what it made.

Each video frame is a 2x2 grid:
    render     <run>/features/color/orbit_*.png   the splat from the orbit camera, holes black
    density    <run>/features/ADD/orbit_*.png     its G channel alone, in grey: the only one the model reads
    reference  <run>/gaussians/<name>.png         the 960x540 photo, the model's reference
    edited     <run>/edited/orbit_*.png           the FLUX.2 output
written to <run>/orbit.mp4, played out and back.
"""

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def density(add_path: Path) -> Image.Image:
    """The ADD image's G channel (density) as a grey RGB tile; R depth and B alpha are dropped."""
    with Image.open(add_path) as add:
        return add.convert("RGB").split()[1].convert("RGB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True, help="A run folder, experiment/<date_time>.")
    parser.add_argument("--fps", type=float, default=8.0)
    args = parser.parse_args()

    renders = sorted((args.run / "features" / "color").glob("orbit_*.png"))
    if not renders:
        raise SystemExit(f"{args.run} has no orbit frames: run utils/extract_features.py with --orbit")
    references = sorted((args.run / "gaussians").glob("*.png"))
    if len(references) != 1:
        raise SystemExit(f"expected one reference photo in {args.run / 'gaussians'}, found {len(references)}")
    reference = Image.open(references[0]).convert("RGB")

    font = ImageFont.load_default(size=28)
    frames = []
    for render_path in renders:
        name = render_path.name
        edited_path = args.run / "edited" / name
        if not edited_path.is_file():
            raise SystemExit(f"{edited_path} is missing: run the editor (stage 3) first")
        tiles = [  # (label, image), row by row
            (f"render  {render_path.stem}", Image.open(render_path).convert("RGB")),
            ("density  (ADD G, what the model reads)", density(args.run / "features" / "ADD" / name)),
            ("reference photo", reference),
            ("edited (FLUX.2)", Image.open(edited_path).convert("RGB")),
        ]
        w, h = reference.size
        grid = Image.new("RGB", (2 * w, 2 * h))
        draw = ImageDraw.Draw(grid)
        for i, (label, tile) in enumerate(tiles):
            x, y = (i % 2) * w, (i // 2) * h
            grid.paste(tile, (x, y))
            draw.text((x + 12, y + 8), label, font=font, fill="white", stroke_width=2, stroke_fill="black")
        frames.append(np.asarray(grid))

    frames += frames[-2:0:-1]  # and back again, without repeating the two ends
    # macro_block_size=2: keep the 1920x1080 grid as it is (h264 only needs even sizes).
    imageio.mimwrite(args.run / "orbit.mp4", frames, fps=args.fps, macro_block_size=2)
    print(f"Wrote {args.run / 'orbit.mp4'}: {len(renders)} orbit frames, {len(frames)} video frames")


if __name__ == "__main__":
    main()
