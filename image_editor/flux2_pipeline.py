"""Lean inference for the fine-tuned FLUX.2 model: FLUX.2-klein-base-4B + LoRA + cam_embed.

One file with no imports from the training repo. It reproduces
src/inference/pipeline.py (InpaintRunner) with the serving recipe the model was evaluated with:
prompt v2, guidance 6, 50 steps, seed 0, bf16, density mask dilated 16 px.
The text encoder is never loaded: the prompt is fixed, so its embeddings are
computed once by encode_prompt.py and read from a .safetensors file.

    from flux2_pipeline import Flux2CameraPipeline

    pipe = Flux2CameraPipeline.from_pretrained("path/to/lora_dir", "prompt_embeds.safetensors")
    image = pipe(
        reference="main.png",       # the real photo the splat was built from, 960x540
        render="render.png",        # the splat rendered at the target camera, holes black
        add="add.png",              # FrameFixer ADD image; only its G (density) channel is read
        K=K, c2w=c2w,               # target camera: 3x3 intrinsics in pixels, 4x4 OpenCV camera-to-world
        K_ref=K_ref, c2w_ref=c2w_ref,   # reference (photo) camera, same conventions
        scene_scale=s,              # divides the camera offset; see INPUTS.html section 3.4
    )
    image.save("out.png")

Conventions (INPUTS.html sections 3 and 4):
* c2w is OpenCV camera-to-world: x right, y down, z forward. Any world frame;
  only the relative pose of the two cameras is used.
* K is in pixels of the 960x540 image, principal point in continuous
  coordinates (image centre = (480, 270)).
* dist / dist_ref are OPENCV (k1, k2, p1, p2); leave them None for a pinhole.
* All three images must have the same size. The model was trained at 960x540 only.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

BASE_MODEL = "black-forest-labs/FLUX.2-klein-base-4B"
BASE_REVISION = "a3b4f4849157f664bdbc776fd7453c2783562f4d"

# The serving recipe (the training repo's config/winner.yaml, serve: and data: blocks).
GUIDANCE_SCALE = 6.0
NUM_INFERENCE_STEPS = 50
SEED = 0
MASK_DILATE_PX = 16
TRAIN_SIZE = (960, 540)

PIXELS_PER_TOKEN = 16          # VAE /8, then 2x2 patchify: one token = one 16x16 pixel block
PACKED_CHANNELS = 128          # 32 latent channels x 2 x 2
CAMERA_FEATURE_DIM = 7         # [m, d (3), c x d (3)] per image token
UNDISTORT_ITERS = 20
DTYPE = torch.bfloat16

LORA_FILE = "pytorch_lora_weights.safetensors"
CAM_FILE = "cam_embed.safetensors"


# --------------------------------------------------------------------------- #
# images and mask (src/models/conditioning.py)
# --------------------------------------------------------------------------- #
def _rgb(x) -> Image.Image:
    """A path or a PIL image -> PIL RGB."""
    if isinstance(x, (str, Path)):
        with Image.open(x) as im:
            return im.convert("RGB")
    return x.convert("RGB")


def _pad_image(img: Image.Image, multiple: int = PIXELS_PER_TOKEN) -> Image.Image:
    """Mirror-pad right/bottom up to `multiple` (conditioning.pad_to_multiple, RGB path).

    540 is not a multiple of 16; left alone the pipeline floor-crops to 528 and
    drops 12 rows. Padded to 544 here and cropped back after decoding.
    """
    w, h = img.size
    nw = -(-w // multiple) * multiple
    nh = -(-h // multiple) * multiple
    if (nw, nh) == (w, h):
        return img.copy()
    out = Image.new(img.mode, (nw, nh), 0)
    out.paste(img, (0, 0))
    if nh > h:
        strip = img.crop((0, 2 * h - nh, w, h)).transpose(Image.FLIP_TOP_BOTTOM)
        out.paste(strip, (0, h))
    if nw > w:
        strip = out.crop((2 * w - nw, 0, w, nh)).transpose(Image.FLIP_LEFT_RIGHT)
        out.paste(strip, (w, 0))
    return out


def _hole_mask(density: Image.Image, dilate_px: int = MASK_DILATE_PX) -> torch.Tensor:
    """Density map (255 = trusted) -> (1, 1, H, W) fp32 continuous hole mask, dilated.

    m = 1 - G / 255, then a (2 px + 1) square max filter (conditioning.hole_mask_tensor
    with continuous=True, and dilate_mask).
    """
    a = np.asarray(density.convert("L"))
    x = torch.from_numpy(1.0 - a.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0)
    if dilate_px <= 0:
        return x
    return F.max_pool2d(x, kernel_size=2 * dilate_px + 1, stride=1, padding=dilate_px)


def _pad_mask(x: torch.Tensor, multiple: int = PIXELS_PER_TOKEN) -> torch.Tensor:
    """Zero-pad (B, C, H, W) bottom/right; the pad strip is 'keep' (conditioning.pad_tensor_to_multiple)."""
    _, _, h, w = x.shape
    nh = -(-h // multiple) * multiple
    nw = -(-w // multiple) * multiple
    if (nh, nw) == (h, w):
        return x
    return F.pad(x, (0, nw - w, 0, nh - h), value=0.0)


def _token_mask(m_px: torch.Tensor, latent_h: int, latent_w: int) -> torch.Tensor:
    """Padded pixel mask (1, 1, H, W) -> (1, N, 1) fp32 token mask, read through fp16.

    Bilinear straight to the token grid, packed row-major, cast through fp16
    because training stored m in fp16 (conditioning.camera_token_mask).
    """
    m = F.interpolate(m_px.float(), size=(latent_h, latent_w), mode="bilinear")
    b, c, h, w = m.shape
    m = m.reshape(b, c, h * w).permute(0, 2, 1)
    return m.to(torch.float16).to(torch.float32)


# --------------------------------------------------------------------------- #
# camera features (src/models/conditioning.py, src/models/camera.py)
# --------------------------------------------------------------------------- #
def _as_t(x, dtype=torch.float64) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(dtype)
    return torch.as_tensor(np.asarray(x, dtype=np.float64)).to(dtype)


def _relative_ref_pose(c2w_tgt, c2w_ref, scene_scale) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference camera in the target frame: R = R_t^T R_r, c = R_t^T (c_r - c_t) / scale (float64)."""
    t, r = _as_t(c2w_tgt), _as_t(c2w_ref)
    rt, rr = t[..., :3, :3], r[..., :3, :3]
    s = _as_t(scene_scale)
    R = rt.transpose(-1, -2) @ rr
    c = (rt.transpose(-1, -2) @ (r[..., :3, 3] - t[..., :3, 3]).unsqueeze(-1)).squeeze(-1)
    return R, c / (s.unsqueeze(-1) if s.ndim else s)


def _camera(K, c2w, K_ref, c2w_ref, scene_scale, dist=None, dist_ref=None) -> dict:
    """The per-view camera dict as camera.sample_camera builds it: fp32 tensors.

    K, dist, K_ref, dist_ref go through float64 -> float32, and R, c are computed
    in float64 then cast to float32, exactly as in training and serving.
    """
    for name, v, shape in (("K", K, (3, 3)), ("K_ref", K_ref, (3, 3)),
                           ("c2w", c2w, (4, 4)), ("c2w_ref", c2w_ref, (4, 4))):
        if tuple(np.shape(v)) != shape:
            raise ValueError(f"{name} must be {shape[0]}x{shape[1]}, got shape {tuple(np.shape(v))}")
    if not float(scene_scale) > 0:
        raise ValueError(f"scene_scale must be > 0, got {scene_scale}")
    zeros = [0.0, 0.0, 0.0, 0.0]
    dist = zeros if dist is None else dist
    dist_ref = zeros if dist_ref is None else dist_ref
    for name, v in (("dist", dist), ("dist_ref", dist_ref)):
        if tuple(np.shape(v)) != (4,):
            raise ValueError(f"{name} must be 4 numbers (k1, k2, p1, p2), got shape {tuple(np.shape(v))}")
    R, c = _relative_ref_pose(c2w, c2w_ref, scene_scale)
    f32 = lambda x: torch.as_tensor(x, dtype=torch.float64).to(torch.float32)  # noqa: E731
    return {"K": f32(K), "dist": f32(dist), "K_ref": f32(K_ref), "dist_ref": f32(dist_ref),
            "R": R.to(torch.float32), "c": c.to(torch.float32)}


def _dist_coeffs(dist, xy: torch.Tensor):
    d = _as_t(dist).to(xy.device)
    if d.ndim > 1:
        d = d.unsqueeze(-2)
    return d[..., 0], d[..., 1], d[..., 2], d[..., 3]


def _undistort_points(xy: torch.Tensor, dist, iters: int = UNDISTORT_ITERS) -> torch.Tensor:
    """Invert the OPENCV (k1, k2, p1, p2) model on normalized coords by fixed-point iteration (float64)."""
    xd = _as_t(xy)
    k1, k2, p1, p2 = _dist_coeffs(dist, xd)
    x, y = xd[..., 0].clone(), xd[..., 1].clone()
    for _ in range(iters):
        r2 = x * x + y * y
        radial = 1.0 + k1 * r2 + k2 * r2 * r2
        dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        x = (xd[..., 0] - dx) / radial
        y = (xd[..., 1] - dy) / radial
    return torch.stack([x, y], dim=-1)


def _token_pixel_centres(latent_h: int, latent_w: int) -> torch.Tensor:
    """(N, 2) float64 pixel (u, v) of every token's patch centre, row-major: u = 16j + 8, v = 16i + 8."""
    p = float(PIXELS_PER_TOKEN)
    i, j = torch.meshgrid(torch.arange(latent_h, dtype=torch.float64),
                          torch.arange(latent_w, dtype=torch.float64), indexing="ij")
    return torch.stack([p * j + p / 2, p * i + p / 2], dim=-1).reshape(-1, 2)


def _token_rays(K, dist, latent_h: int, latent_w: int) -> torch.Tensor:
    """Unit camera-frame rays (1, N, 3) float64 through every token centre: normalize(undistort(K^-1 [u, v, 1]))."""
    K = _as_t(K)
    if K.ndim == 2:
        K = K.unsqueeze(0)
    uv = _token_pixel_centres(latent_h, latent_w).to(K.device)
    pix = torch.cat([uv, torch.ones_like(uv[:, :1])], dim=-1)
    xyz = pix.unsqueeze(0) @ torch.linalg.inv(K).transpose(-1, -2)
    xy = xyz[..., :2] / xyz[..., 2:3]
    if dist is not None:
        d = _as_t(dist).to(K.device)
        if d.ndim == 1:
            d = d.unsqueeze(0).expand(K.shape[0], -1)
        xy = _undistort_points(xy, d)
    rays = torch.cat([xy, torch.ones_like(xy[..., :1])], dim=-1)
    return rays / rays.norm(dim=-1, keepdim=True)


def _camera_features(m: torch.Tensor, cam: dict, latent_h: int, latent_w: int) -> torch.Tensor:
    """(1, 3N, 7) fp32 features for [noisy target | render | reference] (conditioning.camera_token_features).

    noisy and render slots: [m, d_t, 0, 0, 0]; reference slot: [0, R d_r, c x (R d_r)].
    The target camera is the origin of the frame these are written in.
    """
    m = m.float()
    b, n = m.shape[0], m.shape[1]
    if n != latent_h * latent_w:
        raise ValueError(f"mask has {n} tokens, grid is {latent_h}x{latent_w}")
    device = m.device
    d_t = _token_rays(_as_t(cam["K"]).to(device), cam["dist"], latent_h, latent_w).expand(b, -1, -1)
    tgt6 = torch.cat([d_t, torch.zeros_like(d_t)], dim=-1).float()
    tgt = torch.cat([m, tgt6], dim=-1)
    d_r = _token_rays(_as_t(cam["K_ref"]).to(device), cam["dist_ref"], latent_h, latent_w)
    R, c = _as_t(cam["R"]).to(device), _as_t(cam["c"]).to(device)
    if R.ndim == 2:
        R, c = R.unsqueeze(0), c.unsqueeze(0)
    d_rt = d_r @ R.transpose(-1, -2)
    d_rt = d_rt.expand(b, -1, -1)
    mom = torch.linalg.cross(c.unsqueeze(1).expand_as(d_rt), d_rt, dim=-1)
    ref6 = torch.cat([d_rt, mom], dim=-1).float()
    ref = torch.cat([torch.zeros_like(m), ref6], dim=-1)
    return torch.cat([tgt, tgt, ref], dim=1).contiguous()


class _CamEmbedHook:
    """Adds cam_embed(features) to transformer.x_embedder's output (camera.CameraHook).

    Features are set for one pipeline call and cleared afterwards; both CFG
    branches run inside that call, so both see the same features.
    """

    def __init__(self, transformer: torch.nn.Module, linear: torch.nn.Linear):
        self.linear = linear
        self.features: torch.Tensor | None = None
        self.handle = transformer.x_embedder.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        f = self.features
        if f is None:
            raise RuntimeError("cam_embed is attached but no camera features are set")
        if f.ndim != 3 or f.shape[-1] != CAMERA_FEATURE_DIM or f.shape[1] != output.shape[1]:
            raise RuntimeError(f"camera features {tuple(f.shape)} do not fit x_embedder output {tuple(output.shape)}")
        if f.shape[0] not in (1, output.shape[0]):
            raise RuntimeError(f"camera features batch {f.shape[0]} vs model batch {output.shape[0]}")
        w = self.linear.weight
        add = self.linear(f.to(device=w.device, dtype=w.dtype))
        return output + add.to(device=output.device, dtype=output.dtype)


def _load_cam_embed(lora_dir: Path, device, dtype) -> torch.nn.Linear:
    """cam_embed.safetensors -> frozen Linear(7, 3072) in the pipeline dtype (camera.load_serving)."""
    from safetensors import safe_open

    path = lora_dir / CAM_FILE
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        sd = {k: f.get_tensor(k) for k in f.keys()}
    if meta.get("version") != "1" or meta.get("feature_dim") != str(CAMERA_FEATURE_DIM):
        raise ValueError(f"{path}: version {meta.get('version')} feature_dim {meta.get('feature_dim')}, expected 1 / 7")
    if set(sd) != {"weight", "bias"} or sd["weight"].shape[1] != CAMERA_FEATURE_DIM:
        raise ValueError(f"{path}: unexpected tensors {[(k, tuple(v.shape)) for k, v in sd.items()]}")
    # Only the layout these weights were trained with is implemented: mask and camera columns both on.
    if meta.get("use_mask") != "true" or meta.get("use_camera") != "true":
        raise ValueError(f"{path}: use_mask={meta.get('use_mask')} use_camera={meta.get('use_camera')}; "
                         "this lean pipeline supports use_mask=true and use_camera=true only")
    linear = torch.nn.Linear(CAMERA_FEATURE_DIM, sd["weight"].shape[0], bias=True)
    with torch.no_grad():
        linear.weight.copy_(sd["weight"])
        linear.bias.copy_(sd["bias"])
    linear.requires_grad_(False)
    return linear.to(device=device, dtype=dtype).eval()


def load_prompt_embeds(path, device) -> tuple[torch.Tensor, torch.Tensor]:
    """(prompt_embeds, negative_prompt_embeds), each (1, 512, 7680) bf16 on `device`."""
    from safetensors.torch import load_file

    sd = load_file(str(path))
    out = []
    for key in ("prompt_embeds", "negative_prompt_embeds"):
        if key not in sd:
            raise ValueError(f"{path} has no {key!r}; make it with encode_prompt.py")
        t = sd[key]
        if t.shape != (1, 512, 7680) or t.dtype != DTYPE:
            raise ValueError(f"{path}: {key} is {tuple(t.shape)} {t.dtype}, expected (1, 512, 7680) {DTYPE}")
        out.append(t.to(device))
    return out[0], out[1]


# --------------------------------------------------------------------------- #
# pipeline
# --------------------------------------------------------------------------- #
class Flux2CameraPipeline:
    """Loads once; call it per view. Returns the generated PIL image (raw decode, nothing pasted back)."""

    def __init__(self, pipe, cam_hook: _CamEmbedHook, prompt_embeds: torch.Tensor,
                 negative_prompt_embeds: torch.Tensor):
        self.pipe = pipe
        self.cam_hook = cam_hook
        self.prompt_embeds = prompt_embeds
        self.negative_prompt_embeds = negative_prompt_embeds

    @classmethod
    def from_pretrained(cls, lora_dir, prompt_embeds_path, device: str = "cuda",
                        base_model: str = BASE_MODEL, revision: str | None = BASE_REVISION) -> "Flux2CameraPipeline":
        """Base model without its text encoder, plus the LoRA, cam_embed and the cached prompt embeddings.

        lora_dir holds pytorch_lora_weights.safetensors and cam_embed.safetensors.
        prompt_embeds_path is the file encode_prompt.py writes.
        """
        from diffusers import Flux2KleinInpaintPipeline

        lora_dir = Path(lora_dir)
        for p in (lora_dir / LORA_FILE, lora_dir / CAM_FILE, Path(prompt_embeds_path)):
            if not p.is_file():
                raise FileNotFoundError(p)
        pipe = Flux2KleinInpaintPipeline.from_pretrained(
            base_model, revision=revision, text_encoder=None, tokenizer=None, torch_dtype=DTYPE,
        )
        # The mask handed to diffusers is all white (no blend); never binarize it.
        pipe.mask_processor.register_to_config(do_binarize=False)
        pipe.load_lora_weights(str(lora_dir))
        pipe.to(device)
        exec_device = pipe._execution_device
        hook = _CamEmbedHook(pipe.transformer, _load_cam_embed(lora_dir, exec_device, DTYPE))
        pe, npe = load_prompt_embeds(prompt_embeds_path, exec_device)
        return cls(pipe, hook, pe, npe)

    @torch.no_grad()
    def __call__(
        self,
        reference,
        render,
        add,
        K,
        c2w,
        K_ref,
        c2w_ref,
        scene_scale: float,
        dist=None,
        dist_ref=None,
        guidance_scale: float = GUIDANCE_SCALE,
        num_inference_steps: int = NUM_INFERENCE_STEPS,
        seed: int = SEED,
        return_mask: bool = False,
    ):
        """Generate one view.

        reference, render: paths or PIL images (RGB). add: path or PIL image of
        FrameFixer's ADD image (R depth, G density, B alpha); only G is read. A
        single-channel density map also works (its value becomes G).
        With return_mask=True, returns (image, mask): the dilated hole mask the
        model received, as an L image (white = untrusted render).
        """
        from diffusers.utils.torch_utils import randn_tensor

        color = _rgb(render)
        ref = _rgb(reference)
        density = _rgb(add).split()[1]
        sizes = {"render": color.size, "reference": ref.size, "add": density.size}
        if len(set(sizes.values())) != 1:
            raise ValueError(f"images differ in size: {sizes}")
        w, h = color.size
        if (w, h) != TRAIN_SIZE:
            warnings.warn(f"input is {w}x{h}; the model was trained at {TRAIN_SIZE[0]}x{TRAIN_SIZE[1]} only")

        p = PIXELS_PER_TOKEN
        lh, lw = -(-h // p), -(-w // p)
        device = self.pipe._execution_device

        # mask m and camera features, on CPU, then to the device
        m_px = _hole_mask(density)
        m_tok = _token_mask(_pad_mask(m_px), lh, lw)
        cam = _camera(K, c2w, K_ref, c2w_ref, scene_scale, dist, dist_ref)
        feats = _camera_features(m_tok, cam, lh, lw).to(device)

        # pad to a multiple of 16 so the pipeline does not floor-crop 540 to 528
        color_p = _pad_image(color)
        ref_p = _pad_image(ref)

        # starting noise from a CPU generator; the same generator then goes to the pipeline
        generator = torch.Generator(device="cpu").manual_seed(seed)
        noise = randn_tensor((1, PACKED_CHANNELS, lh, lw), generator=generator, device=device, dtype=DTYPE)

        self.cam_hook.features = feats
        try:
            out = self.pipe(
                prompt_embeds=self.prompt_embeds,
                negative_prompt_embeds=self.negative_prompt_embeds,
                image=color_p,
                mask_image=Image.new("L", color_p.size, 255),   # all white: the model owns every token
                image_reference=ref_p,
                strength=1.0,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator,
                latents=noise,
            ).images[0]
        finally:
            self.cam_hook.features = None

        if out.size != color_p.size:
            out = out.resize(color_p.size, Image.LANCZOS)
        out = out.crop((0, 0, w, h))
        if return_mask:
            mask = Image.fromarray((m_px[0, 0].cpu().numpy() * 255).astype(np.uint8))
            return out, mask
        return out
