"""Optional: outpaint the editor's reference photo with the base FLUX.2 model (no LoRA).

The editor (image_editor/generate.py) knows the scene only through its reference photo, so
whatever lies just outside the photo's frame it has to invent when a new camera turns or pulls
back. This widens the photo first: the 960x540 photo goes in the middle of a larger canvas
(default 1280x720), FLUX.2-klein-base-4B paints the border around it, and the photo's own pixels
are pasted back unchanged.

The editor takes 960x540 references only (the size it was trained at, and the size of the
render), so the canvas is scaled back down to 960x540: the same photo seen through a wider lens.
That lens, K, is written next to it for generate.py --reference-k.

    python utils/outpaint_reference.py --image <run>/gaussians/wild.png \\
        --cameras <run>/features/cameras.json --output <run>/reference
writes  <output>/<name>.png          the new reference, 960x540
        <output>/<name>.json         its K (the wider lens)
        <output>/<name>_canvas.png   the outpainted canvas at full size, to look at
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

# The base model, revision and recipe the editor uses, from one place.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "image_editor"))
from flux2_pipeline import BASE_MODEL, BASE_REVISION, DTYPE, GUIDANCE_SCALE, NUM_INFERENCE_STEPS, SEED  # noqa: E402

PROMPT = (
    "A wider view of the same photograph. Continue the scene naturally beyond the edges of the "
    "frame, with the same lighting, colours, sharpness and depth of field. No borders, frames or text."
)
# The mask reaches this far into the photo, so the model paints across the seam, and the photo is
# blended back over the same band (from the painted border at its edge to its own pixels at SEAM_PX)
# instead of pasted: the painted border comes out of the VAE a little off in colour, so a hard paste
# leaves a visible edge.
SEAM_PX = 16


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", type=Path, required=True, help="The 960x540 photo from stage 1.")
    parser.add_argument("--cameras", type=Path, required=True, help="cameras.json from stage 3: the photo's K.")
    parser.add_argument("--output", type=Path, required=True, help="Folder for the new reference.")
    parser.add_argument("--canvas", type=int, nargs=2, default=(1280, 720), metavar=("W", "H"),
                        help="Outpainted size; multiples of 16. 1280x720 adds a third to each side's span.")
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    photo = Image.open(args.image).convert("RGB")
    w, h = photo.size
    cw, ch = args.canvas
    if cw < w or ch < h or cw % 16 or ch % 16:
        raise SystemExit(f"--canvas must be at least {w}x{h} and a multiple of 16, got {cw}x{ch}")
    left, top = (cw - w) // 2, (ch - h) // 2

    # The canvas: the photo in the middle, its edge pixels stretched outwards and blurred as a colour
    # hint. The pipeline also shows the model this canvas as context, so a black border would read
    # as black content. The mask is white where the model paints: the border plus a thin seam.
    padded = np.pad(np.asarray(photo), ((top, ch - h - top), (left, cw - w - left), (0, 0)), mode="edge")
    canvas = Image.fromarray(padded).filter(ImageFilter.GaussianBlur(32))
    canvas.paste(photo, (left, top))
    mask = Image.new("L", (cw, ch), 255)
    mask.paste(0, (left + SEAM_PX, top + SEAM_PX, left + w - SEAM_PX, top + h - SEAM_PX))

    from diffusers import Flux2KleinInpaintPipeline

    start = time.time()
    pipe = Flux2KleinInpaintPipeline.from_pretrained(BASE_MODEL, revision=BASE_REVISION, torch_dtype=DTYPE)
    pipe.to(args.device)
    print(f"[time] FLUX.2 base load: {time.time() - start:.1f}s", flush=True)

    start = time.time()
    with torch.no_grad():
        out = pipe(
            prompt=args.prompt, image=canvas, mask_image=mask, width=cw, height=ch, strength=1.0,
            num_inference_steps=NUM_INFERENCE_STEPS, guidance_scale=GUIDANCE_SCALE,
            generator=torch.Generator(device="cpu").manual_seed(SEED),
        ).images[0]
    print(f"[time] outpaint: {time.time() - start:.1f}s", flush=True)
    if out.size != (cw, ch):
        out = out.resize((cw, ch), Image.Resampling.LANCZOS)
    # The photo's own pixels, exactly, except a SEAM_PX band at its edge that fades into the border.
    y, x = np.mgrid[0:h, 0:w]
    edge = np.minimum.reduce([x, w - 1 - x, y, h - 1 - y]).astype(np.float32)
    alpha = Image.fromarray((np.clip(edge / SEAM_PX, 0.0, 1.0) * 255).round().astype(np.uint8))
    out.paste(photo, (left, top), alpha)

    # The wider lens: the photo's K moved onto the canvas, then scaled down to w x h. K uses the
    # pixel-centre convention (render.source_camera: cx = (W - 1) / 2), hence the +-0.5.
    K = np.array(json.loads(args.cameras.read_text())["K"], dtype=np.float64)
    sx, sy = w / cw, h / ch
    K_ref = K.copy()
    K_ref[0, 0], K_ref[1, 1] = K[0, 0] * sx, K[1, 1] * sy
    K_ref[0, 2] = (K[0, 2] + 0.5 + left) * sx - 0.5
    K_ref[1, 2] = (K[1, 2] + 0.5 + top) * sy - 0.5

    args.output.mkdir(parents=True, exist_ok=True)
    stem = args.image.stem
    out.save(args.output / f"{stem}_canvas.png")
    out.resize((w, h), Image.Resampling.LANCZOS).save(args.output / f"{stem}.png")
    (args.output / f"{stem}.json").write_text(json.dumps({"K": K_ref.tolist(), "canvas": [cw, ch]}, indent=1))
    hfov = lambda k: math.degrees(2.0 * math.atan(w / (2.0 * k[0, 0])))  # noqa: E731
    print(f"Wrote {args.output / f'{stem}.png'}: {cw}x{ch} canvas, field of view {hfov(K):.1f} -> {hfov(K_ref):.1f} deg")


if __name__ == "__main__":
    main()
