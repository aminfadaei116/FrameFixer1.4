"""One-time: encode the serving prompt and the empty CFG prompt into prompt_embeds.safetensors.

The model always serves the same prompt (editing_prompt_v2.txt) with
classifier-free guidance against the empty prompt "", so both text embeddings
are fixed. This script loads only the Qwen3 text encoder of
FLUX.2-klein-base-4B, runs the pipeline's own encode_prompt on both, and
saves them. flux2_pipeline.py then never loads the text encoder.

    CUDA_VISIBLE_DEVICES=0 python encode_prompt.py
    CUDA_VISIBLE_DEVICES=0 python encode_prompt.py --prompt-file editing_prompt_v2.txt --out prompt_embeds.safetensors

Output tensors, (1, 512, 7680) bf16 each: prompt_embeds, negative_prompt_embeds.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def main(argv=None) -> int:
    from flux2_pipeline import BASE_MODEL, BASE_REVISION, DTYPE

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt-file", default=str(HERE / "editing_prompt_v2.txt"))
    ap.add_argument("--out", default=str(HERE / "prompt_embeds.safetensors"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--base-model", default=BASE_MODEL)
    ap.add_argument("--revision", default=BASE_REVISION)
    args = ap.parse_args(argv)

    from diffusers import Flux2KleinInpaintPipeline
    from safetensors.torch import save_file

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; delete it first or pass another --out")
    # Stripped, exactly as the repo's serving code reads the prompt file.
    prompt = Path(args.prompt_file).read_text().strip()

    # Text encoder and tokenizer only: the transformer and VAE are not needed to encode.
    pipe = Flux2KleinInpaintPipeline.from_pretrained(
        args.base_model, revision=args.revision, transformer=None, vae=None, torch_dtype=DTYPE,
    ).to(args.device)
    with torch.no_grad():
        pe, _ = pipe.encode_prompt(prompt=prompt, device=args.device)
        npe, _ = pipe.encode_prompt(prompt="", device=args.device)
    tensors = {"prompt_embeds": pe.to(DTYPE).cpu().contiguous(),
               "negative_prompt_embeds": npe.to(DTYPE).cpu().contiguous()}
    for k, t in tensors.items():
        if t.shape != (1, 512, 7680):
            raise SystemExit(f"{k} has shape {tuple(t.shape)}, expected (1, 512, 7680)")
    meta = {"base_model": args.base_model, "revision": str(args.revision), "prompt_file": Path(args.prompt_file).name,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(), "negative_prompt": "",
            "prompt": prompt}
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out), metadata=meta)
    print(f"wrote {out}: prompt_embeds and negative_prompt_embeds, (1, 512, 7680) {DTYPE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
