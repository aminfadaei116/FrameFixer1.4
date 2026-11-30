"""Orbit video: every orbit frame of a run, the raw render next to the edited image.

Reads <run>/features/color/orbit_*.png (stage 2, extract_features.py --orbit) and
<run>/edited/orbit_*.png (stage 3, the FLUX.2 editor), and writes <run>/orbit.mp4:
[render | edited] side by side, played out and back.
"""

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True, help="A run folder, experiment/<date_time>.")
    parser.add_argument("--fps", type=float, default=8.0)
    args = parser.parse_args()

    renders = sorted((args.run / "features" / "color").glob("orbit_*.png"))
    if not renders:
        raise SystemExit(f"{args.run} has no orbit frames: run extract_features.py with --orbit")

    font = ImageFont.load_default(size=28)
    frames = []
    for render_path in renders:
        edited_path = args.run / "edited" / render_path.name
        if not edited_path.is_file():
            raise SystemExit(f"{edited_path} is missing: run the editor (stage 3) first")
        render, edited = Image.open(render_path).convert("RGB"), Image.open(edited_path).convert("RGB")
        pair = Image.new("RGB", (render.width + edited.width, render.height))
        pair.paste(render, (0, 0))
        pair.paste(edited, (render.width, 0))
        draw = ImageDraw.Draw(pair)
        for x, label in ((0, f"render  {render_path.stem}"), (render.width, "edited (FLUX.2)")):
            draw.text((x + 12, 8), label, font=font, fill="white", stroke_width=2, stroke_fill="black")
        frames.append(np.asarray(pair))

    frames += frames[-2:0:-1]  # and back again, without repeating the two ends
    # macro_block_size=2: keep 960x540 frames as they are (h264 only needs even sizes).
    imageio.mimwrite(args.run / "orbit.mp4", frames, fps=args.fps, macro_block_size=2)
    print(f"Wrote {args.run / 'orbit.mp4'}: {len(renders)} orbit frames, {len(frames)} video frames")


if __name__ == "__main__":
    main()
