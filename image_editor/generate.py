"""Stage 3: fill every novel-view render of a run with the fine-tuned FLUX.2 model.

Reads what stages 1 and 2 wrote:
    <reference>                      the 960x540 photo SHARP saw (utils/predict_gaussians.py --resize)
                                     or its outpainted, wider-lens version (--reference-k)
    <features>/cameras.json          K (the photo's lens), each view's camera-to-world (`source` is
                                     the photo itself) and intrinsics (a re-shot may zoom), and
                                     pivot_depth_m, the depth at the image centre (scene scale)
    <features>/color/<view>.png      the render, holes black
    <features>/ADD/<view>.png        R depth, G density, B alpha; the model reads G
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
parser.add_argument("--reference-k", type=Path, default=None,
                    help="JSON with the reference's own K, when it is not the photo's lens "
                         "(utils/outpaint_reference.py writes one). Default: the photo's K.")
parser.add_argument("--lora-dir", type=Path, required=True, help="pytorch_lora_weights + cam_embed .safetensors")
parser.add_argument("--output", type=Path, required=True, help="Folder for the filled images.")
parser.add_argument("--prompt-embeds", type=Path, default=HERE / "prompt_embeds.safetensors")
args = parser.parse_args()

cameras = json.loads((args.features / "cameras.json").read_text())
K = cameras["K"]
K_ref = json.loads(args.reference_k.read_text())["K"] if args.reference_k else K  # wider if outpainted
intrinsics = cameras.get("intrinsics", {})  # older runs: every view kept the photo's lens K
views = {name: np.array(c2w) for name, c2w in cameras["views"].items() if name != "source"}
if not views:
    sys.exit("cameras.json has no novel views: run utils/extract_features.py with --feedback, --view or --orbit")

# The model reads the camera offset in scene units, not metres. The unit is the phone tests'
# rule: a 10 degree orbit about the pivot at depth d puts the camera 0.13 units away, so
# scene_scale = 2 d sin(5 deg) / 0.13 = 1.34 d. d is stage 2's pivot, the subject's depth.
d = float(cameras["pivot_depth_m"])
scene_scale = 2.0 * d * math.sin(math.radians(5.0)) / 0.13
print(f"pivot depth {d:.2f} m -> scene scale {scene_scale:.2f} m", flush=True)

start = time.time()
pipe = Flux2CameraPipeline.from_pretrained(args.lora_dir, args.prompt_embeds, device="cuda")
print(f"[time] FLUX.2 load: {time.time() - start:.1f}s", flush=True)
args.output.mkdir(parents=True, exist_ok=True)
for name, c2w in views.items():
    start = time.time()
    image = pipe(
        reference=args.reference,
        render=args.features / "color" / f"{name}.png",
        add=args.features / "ADD" / f"{name}.png",
        K=intrinsics.get(name, K), c2w=c2w,  # the novel view, through its own lens
        K_ref=K_ref, c2w_ref=np.eye(4),  # the photo: SHARP's Gaussians live in its camera frame
        scene_scale=scene_scale,
    )
    image.save(args.output / f"{name}.png")
    # |c|: the trained range is about 0.07-0.32 (a pure turn in place gives 0). zoom: the
    # view's focal length / the photo's; training always kept the lens (zoom 1).
    c = np.linalg.norm(c2w[:3, 3]) / scene_scale
    zoom = intrinsics.get(name, K)[0][0] / K[0][0]
    print(f"{name}: |c| {c:.3f}, zoom {zoom:.2f}, {time.time() - start:.1f}s -> {args.output / f'{name}.png'}",
          flush=True)
