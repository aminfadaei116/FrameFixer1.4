"""Photo judge: a VLM (Qwen3.8-27B) describes each image and, as a professional photographer,
says how the shot could have been taken better (zoom, camera angle, position, framing, light...).

    CUDA_VISIBLE_DEVICES=4 conda run --no-capture-output -n vlmm \\
        python judge/judge.py sample_image/group.jpg sample_image/selfi.jpg --output experiment/judge

Writes <output>/<image stem>.json for every image (and prints it). The JSON follows SCHEMA below:
    scene                  what is in the picture: summary, subjects, setting, lighting, mood
    photographer_feedback  score 1-10, strengths, issues, and concrete suggestions, each with a
                           category (zoom, camera_angle, ...), the change to make, why, and priority
    camera_move            the camera suggestions as one re-shot, in numbers the pipeline can render:
                           where the camera stands (orbit, elevation, distance), where it points
                           (shift, roll) and the lens (zoom). judge/camera.py turns it into new
                           extrinsics and intrinsics (utils/extract_features.py --feedback).
Any .md / .txt files in judge/knowledge/ are added to the prompt as extra guidelines.
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen3.8-27B"
MAX_PIXELS = 1600 * 1200  # larger photos are downscaled: enough detail, far fewer vision tokens

# camera_move fields and their allowed ranges, shared with feedback_to_camera(), which clamps to them.
sys.path.insert(0, str(HERE))
from camera import CAMERA_MOVE  # noqa: E402

CATEGORIES = ["zoom", "camera_angle", "camera_position", "framing", "lighting",
              "focus_depth_of_field", "exposure", "timing_subject", "other"]
SCHEMA = {
    "type": "object",
    "properties": {
        "scene": {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "subjects": {"type": "array", "items": {"type": "string"}},
                "setting": {"type": "string"},
                "lighting": {"type": "string"},
                "mood": {"type": "string"},
            },
            "required": ["summary", "subjects", "setting", "lighting", "mood"],
        },
        "photographer_feedback": {
            "type": "object",
            "properties": {
                "overall_score": {"type": "integer", "minimum": 1, "maximum": 10},
                "strengths": {"type": "array", "items": {"type": "string"}},
                "issues": {"type": "array", "items": {"type": "string"}},
                "suggestions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "category": {"type": "string", "enum": CATEGORIES},
                            "change": {"type": "string"},
                            "why": {"type": "string"},
                            "priority": {"type": "string", "enum": ["high", "medium", "low"]},
                        },
                        "required": ["category", "change", "why", "priority"],
                    },
                },
            },
            "required": ["overall_score", "strengths", "issues", "suggestions"],
        },
        "camera_move": {
            "type": "object",
            "properties": {
                # No minimum / maximum: xgrammar 0.2.0 builds a broken grammar for bounded floats
                # (it rejects 0 and 1.0 and accepts "0,25"). The prompt states the ranges and
                # feedback_to_camera() clamps to them.
                **{k: {"type": "number"} for k in CAMERA_MOVE},
                "explanation": {"type": "string"},
            },
            "required": [*CAMERA_MOVE, "explanation"],
        },
    },
    "required": ["scene", "photographer_feedback", "camera_move"],
}

PROMPT = """You are a professional photographer reviewing a photo. Do three things.

1. Describe the scene: what is in the picture, the main subjects, the setting, the light, the mood.
2. Imagine you were the one standing there taking this picture. Give feedback on how to take a
   better shot of the same scene. Focus on what the photographer controls at capture time:
   - zoom / focal length (zoom in or out, wider or tighter, roughly by how much)
   - camera angle (raise or lower the camera, tilt up or down, level the horizon)
   - camera position (step left, right, closer, back; change the viewpoint)
   - framing and composition (subject placement, cropping of heads or limbs, distracting edges,
     headroom, rule of thirds, background clutter)
   - lighting, focus / depth of field, exposure, timing (moment, expressions, people's poses)
   Be concrete and actionable, e.g. "step about one metre back and zoom out slightly so the feet
   are not cut off", not "improve the composition". Mention only changes that would really help,
   most important first. If the photo is already good, say so and keep the suggestions few.
3. Turn your camera suggestions (zoom, angle, position, framing) into ONE better shot of the same
   scene, as numbers. The new picture will be rendered from a 3D reconstruction of this photo:
   you can move and turn the camera and change the focal length. The "subject" below is whatever
   is at the centre of the current picture. Start from the current camera.
   Where the camera stands:
   - orbit_deg ({orbit_deg}): walk around the subject, keeping it centred. + = walk to your right,
     - = to your left. 0 = stay.
   - elevation_deg ({elevation_deg}): raise (+) the camera on an arc around the subject so you look down
     on it more, or lower (-) it so you look up at it more. 0 = same height.
   - distance ({distance}): new distance to the subject / current distance. < 1 = step closer,
     > 1 = step back. 1 = stay.
   Where it points:
   - shift_x, shift_y ({shift_x}): slide the framing so the picture content moves right
     (+shift_x) or left (-), down (+shift_y) or up (-), as a fraction of the frame width / height.
     E.g. shift_x = -0.17 puts what is now in the centre on the left third; shift_y = +0.1 moves
     the content down, adding space above heads. 0 = keep it centred.
   - roll_deg ({roll_deg}): rotate the camera about the lens to level a tilted horizon. + fixes a
     horizon that slopes down toward the right of the picture, - one that slopes down to the left.
   The lens:
   - zoom ({zoom}): focal length multiplier. > 1 = zoom in (narrower view, tighter framing),
     < 1 = zoom out (wider view, more of the surroundings). 1 = same lens.
   The subject's size in the frame changes by zoom / distance. Choose how to get there the way a
   photographer would: walking changes the perspective and how much background shows behind the
   subject, zooming changes only the framing, and the two can be combined (e.g. step back and zoom
   in to flatten a wide-angle close-up of a face). Small, realistic moves are best; stay inside the
   ranges. Changes outside the camera (lighting, timing, poses) cannot be rendered: leave them out
   here. If the framing is already right, use 0 everywhere and 1 for distance and zoom. In
   "explanation", say in one or two sentences what the new shot does.

Answer with one JSON object only, in exactly this format:
{{
  "scene": {{
    "summary": "<2-4 sentences>",
    "subjects": ["<subject>", ...],
    "setting": "<where>",
    "lighting": "<light quality and direction>",
    "mood": "<mood>"
  }},
  "photographer_feedback": {{
    "overall_score": <integer 1-10>,
    "strengths": ["<what works>", ...],
    "issues": ["<what does not work>", ...],
    "suggestions": [
      {{"category": "<one of: {categories}>",
       "change": "<what to do differently when taking the shot>",
       "why": "<what it improves>",
       "priority": "<high|medium|low>"}}
    ]
  }},
  "camera_move": {{
    "orbit_deg": <number>, "elevation_deg": <number>, "distance": <number>,
    "shift_x": <number>, "shift_y": <number>, "roll_deg": <number>, "zoom": <number>,
    "explanation": "<what the new shot changes>"
  }}
}}""".format(
    categories=", ".join(CATEGORIES),
    **{k: f"{lo:g} to {hi:g}" for k, (lo, hi) in CAMERA_MOVE.items()},
)


def build_prompt():
    notes = sorted(p for p in (HERE / "knowledge").glob("*") if p.suffix in (".md", ".txt"))
    if not notes:
        return PROMPT
    extra = "\n\n".join(f"## {p.stem}\n{p.read_text().strip()}" for p in notes)
    return f"{PROMPT}\n\nFollow these photography guidelines where they apply:\n\n{extra}"


def load_image(path):
    image = Image.open(path).convert("RGB")
    scale = (MAX_PIXELS / (image.width * image.height)) ** 0.5
    if scale < 1:
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
    return image


def parse_json(text):
    """The answer after the model's thinking; tolerates ```json fences around it."""
    text = text.split("</think>")[-1].strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object in the answer:\n{text}")
    return json.loads(match.group(0))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", type=Path, nargs="+", help="Images to judge.")
    parser.add_argument("--output", type=Path, default=Path("experiment/judge"), help="Folder for the JSON files.")
    parser.add_argument("--model", default=MODEL, help="Hugging Face id or local path.")
    parser.add_argument("--effort", default="medium", choices=["low", "medium", "xhigh", "off"],
                        help="Qwen3.8 reasoning effort; 'off' answers without thinking (fastest).")
    parser.add_argument("--max-tokens", type=int, default=16384, help="Thinking + answer token budget.")
    parser.add_argument("--tp", type=int, default=1, help="Tensor-parallel GPUs.")
    parser.add_argument("--gpu-memory", type=float, default=0.55,
                        help="Share of the GPU vLLM may take (it needs that much free): 51 GB of weights "
                             "plus KV cache. vLLM's default 0.92 fails on a shared GPU.")
    parser.add_argument("--eager", action="store_true",
                        help="Skip torch.compile and CUDA graphs: starts much faster, generates slower.")
    args = parser.parse_args()
    t0 = time.time()

    # The model is bf16; vLLM's DeepGEMM (FP8) warmup crashes when deep_gemm is not installed.
    os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    thinking = args.effort != "off"
    print(f"[time] python + vLLM import: {time.time() - t0:.1f}s", flush=True)
    t_load = time.time()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        max_model_len=args.max_tokens + 8192,  # room for the image, the prompt and the answer
        # The largest image load_image() sends. Without it vLLM profiles memory with a 16 MP dummy
        # image (Qwen3.8's maximum), which roughly doubles startup (~230 s -> ~125 s measured).
        limit_mm_per_prompt={"image": {"count": 1, "width": 1600, "height": 1200}, "video": 0},
        mm_processor_kwargs={"size": {"longest_edge": MAX_PIXELS, "shortest_edge": 65536}},
        # With thinking on, the JSON schema is enforced only after </think>, so the reasoning stays free.
        reasoning_parser="qwen3" if thinking else None,
        enforce_eager=args.eager,
        gpu_memory_utilization=args.gpu_memory,
        # A few images per run, not 1024 parallel requests (vLLM's default): this hybrid model needs
        # a cache block per request, and fewer CUDA graphs are captured at startup.
        max_num_seqs=16,
    )
    print(f"[time] VLM load (weights, compile, CUDA graphs): {time.time() - t_load:.1f}s", flush=True)
    # The model card's recommended sampling for each mode.
    if thinking:
        sampling = dict(temperature=1.0, top_p=0.95, top_k=20, presence_penalty=0.0)
    else:
        sampling = dict(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5)
    params = SamplingParams(max_tokens=args.max_tokens, structured_outputs=StructuredOutputsParams(json=SCHEMA),
                            **sampling)
    template = {"enable_thinking": thinking}
    if thinking:
        template["reasoning_effort"] = args.effort

    prompt = build_prompt()
    conversations = [[{"role": "user", "content": [
        {"type": "image_pil", "image_pil": load_image(path)},
        {"type": "text", "text": prompt},
    ]}] for path in args.images]

    start = time.time()
    outputs = llm.chat(conversations, params, chat_template_kwargs=template)
    tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
    elapsed = time.time() - start
    print(f"[time] VLM generation: {elapsed:.1f}s for {len(args.images)} image(s), {tokens} tokens "
          f"(thinking + answer, {tokens / elapsed:.0f} tok/s)", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    failed = 0
    for path, out in zip(args.images, outputs):
        completion = out.outputs[0]
        try:
            result = parse_json(completion.text)
        except ValueError as error:  # json.JSONDecodeError is a ValueError
            failed += 1
            print(f"{path}: could not parse the answer (finish_reason={completion.finish_reason}): {error}",
                  file=sys.stderr)
            (args.output / f"{path.stem}.raw.txt").write_text(completion.text)
            continue
        result = {"image": str(path), "model": args.model, **result}
        text = json.dumps(result, indent=2, ensure_ascii=False)
        (args.output / f"{path.stem}.json").write_text(text + "\n")
        print(f"\n=== {path} -> {args.output / (path.stem + '.json')}\n{text}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
