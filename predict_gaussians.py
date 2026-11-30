"""Stage 1: one image -> 3D Gaussians (.ply) with SHARP.

Same steps as `sharp predict`, for a single image: load the checkpoint, run the predictor,
save the Gaussians. The .ply also stores the focal length and image size, so stage 2 can
render through the camera the Gaussians were reconstructed from.

With `--resize W H` the image is first cut to the W:H aspect (centred) and resized to W x H,
and that image is saved next to the .ply (<output>.png). The image editor needs this: it
works at 960x540 only, with this exact image as its reference photo.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from sharp.cli.predict import DEFAULT_MODEL_URL, predict_image
from sharp.models import PredictorParams, create_predictor
from sharp.utils import io
from sharp.utils.gaussians import save_ply

LOGGER = logging.getLogger("predict_gaussians")


def crop_and_resize(image: np.ndarray, f_px: float, width: int, height: int) -> tuple[np.ndarray, float]:
    """Centre-crop to the width:height aspect, resize to width x height; scale the focal length with it."""
    h, w = image.shape[:2]
    if w / h >= width / height:   # too wide: keep the full height
        crop_w, crop_h = h * width / height, float(h)
    else:                         # too tall: keep the full width
        crop_w, crop_h = float(w), w * height / width
    left, top = (w - crop_w) / 2.0, (h - crop_h) / 2.0
    box = (left, top, left + crop_w, top + crop_h)
    resized = Image.fromarray(image).resize((width, height), Image.Resampling.LANCZOS, box=box)
    return np.asarray(resized), f_px * width / crop_w


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", type=Path, required=True, help="Input image.")
    parser.add_argument("--output", type=Path, required=True, help="The .ply to write.")
    parser.add_argument(
        "--checkpoint", type=Path, default=None, help="Local .pt; default downloads SHARP's."
    )
    parser.add_argument(
        "--resize", type=int, nargs=2, default=None, metavar=("W", "H"),
        help="Cut the image to W:H (centred) and resize to W x H first; also saves <output>.png.",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(message)s")

    if args.checkpoint is None:
        state_dict = torch.hub.load_state_dict_from_url(DEFAULT_MODEL_URL, progress=True)
    else:
        state_dict = torch.load(args.checkpoint, weights_only=True)
    predictor = create_predictor(PredictorParams())
    predictor.load_state_dict(state_dict)
    predictor.eval().to(args.device)

    # f_px comes from the EXIF focal length, or a 30 mm guess when there is none.
    image, _, f_px = io.load_rgb(args.image)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.resize is not None:
        image, f_px = crop_and_resize(image, f_px, *args.resize)
        io.save_image(image, args.output.with_suffix(".png"))
    height, width = image.shape[:2]
    gaussians = predict_image(predictor, image, f_px, torch.device(args.device))

    save_ply(gaussians, f_px, (height, width), args.output)
    LOGGER.info("Saved %d Gaussians to %s", gaussians.mean_vectors.shape[1], args.output)


if __name__ == "__main__":
    main()
