"""Stage 3: fill every novel-view render of a run with the fine-tuned FLUX.2 model.

Reads what stages 1 and 2 wrote:
    <reference>                      the 960x540 photo SHARP saw (predict_gaussians.py --resize)
    <features>/cameras.json          K and each view's camera-to-world; `source` is the photo itself
    <features>/color/<view>.png      the render, holes black
    <features>/ADD/<view>.png        R depth, G density, B alpha; the model reads G
    <features>/depth/source.npy      depth of the photo's own view (sets the scene scale)
and writes <output>/<view>.png for every novel view.

    python image_editor/generate.py --features <run>/features --reference <run>/gaussians/wild.png \\
        --lora-dir <lora> --output <run>/edited
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from flux2_pipeline import Flux2CameraPipeline

HERE = Path(__file__).resolve().parent

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--features", type=Path, required=True, help="Stage 2 output folder.")
parser.add_argument("--reference", type=Path, required=True, help="The 960x540 photo from stage 1.")
parser.add_argument("--lora-dir", type=Path, required=True, help="pytorch_lora_weights + cam_embed .safetensors")
parser.add_argument("--output", type=Path, required=True, help="Folder for the filled images.")
parser.add_argument("--prompt-embeds", type=Path, default=HERE / "prompt_embeds.safetensors")
args = parser.parse_args()

cameras = json.loads((args.features / "cameras.json").read_text())
K = cameras["K"]
views = {name: np.array(c2w) for name, c2w in cameras["views"].items() if name != "source"}
if not views:
    sys.exit("cameras.json has no novel views: add --view lines to pipeline.sh")

# The model reads the camera offset in scene units, not metres. The unit is the phone tests'
# rule: a 10 degree orbit about the median depth d of the photo puts the camera 0.13 units
# away, so scene_scale = 2 d sin(5 deg) / 0.13 = 1.34 d.
d = float(np.nanmedian(np.load(args.features / "depth" / "source.npy")))
if not d > 0:
    sys.exit("depth/source.npy has no covered pixel")
scene_scale = 2.0 * d * math.sin(math.radians(5.0)) / 0.13
print(f"median depth {d:.2f} m -> scene scale {scene_scale:.2f} m", flush=True)

pipe = Flux2CameraPipeline.from_pretrained(args.lora_dir, args.prompt_embeds, device="cuda")
args.output.mkdir(parents=True, exist_ok=True)
for name, c2w in views.items():
    start = time.time()
    image = pipe(
        reference=args.reference,
        render=args.features / "color" / f"{name}.png",
        add=args.features / "ADD" / f"{name}.png",
        K=K, c2w=c2w,                    # the novel view
        K_ref=K, c2w_ref=np.eye(4),      # the photo: SHARP's Gaussians live in its camera frame
        scene_scale=scene_scale,
    )
    image.save(args.output / f"{name}.png")
    # |c|: the trained range is about 0.07-0.32 (a pure turn in place gives 0).
    c = np.linalg.norm(c2w[:3, 3]) / scene_scale
    print(f"{name}: |c| {c:.3f}, {time.time() - start:.1f}s -> {args.output / f'{name}.png'}", flush=True)
