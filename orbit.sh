#!/usr/bin/env bash
# Orbit video only: a frozen copy of pipeline.sh's orbit path (2026-12-02), kept so pipeline.sh
# can change. No judge and no extra --view lines, just what orbit.mp4 needs. Each run writes to
# its own folder, experiment/<date_time>_orbit/:
#   1. photo                 -> <run>/gaussians/<name>.ply + <name>.png (960x540)  (SHARP, utils/predict_gaussians.py)
#   2. <run>/gaussians/*.ply -> <run>/features/<map>/orbit_XX.png                (render/, utils/extract_features.py)
#   3. orbit renders         -> <run>/edited/orbit_XX.png, holes filled         (FLUX.2, image_editor/generate.py)
#   4. orbit frames          -> <run>/orbit.mp4, render, density, reference, edited (utils/orbit_video.py)
# Stages 1, 2 and 4 need the `sharp` conda env, stage 3 the `fluxfill` env. All need a CUDA GPU:
#   CUDA_VISIBLE_DEVICES=4 bash orbit.sh [image]      (default sample_image/wild.jpg)
set -e
cd "$(dirname "$0")"

# Use the ml-sharp submodule code rather than whatever copy is installed in the env.
export PYTHONPATH="$PWD/ml-sharp/src"
PYTHON="conda run --no-capture-output -n sharp python"
EDITOR="conda run --no-capture-output -n fluxfill python"
# The editor's fine-tuned weights, and the Hugging Face cache that holds its base model.
LORA=/shared/noice2322/FLUX.2-klein-trainer/outputs/lora_dl3dv_density_half_b_cam_l1loss_1000/final
export HF_HOME="${HF_HOME:-/shared/huggingface}"

IMAGE="${1:-sample_image/wild.jpg}"
NAME="$(basename "${IMAGE%.*}")"
RUN="experiment/$(date +%Y-%m-%d_%H-%M-%S)_orbit"
echo "Saving results to $RUN"

# Helical orbit: DEGREES TURNS BACK FRAMES. The camera circles the line of sight DEGREES
# off-axis (seen from the depth at the image centre) TURNS times, pulling back (zooming out) BACK x
# that depth away from it, always looking at it. Every frame also goes through the editor
# (~16-30 s each), so FRAMES sets the run time.
ORBIT=(--orbit 10 1 0.3 16)

# 1. Image -> 3D Gaussians (.ply), from the image cut to 960x540: the editor's size and reference photo
$PYTHON utils/predict_gaussians.py --image "$IMAGE" --resize 960 540 --output "$RUN/gaussians/$NAME.ply"

# 2. 3D Gaussians -> color, alpha, mask, depth, density and ADD maps for every orbit frame
$PYTHON utils/extract_features.py --ply "$RUN/gaussians/$NAME.ply" --output "$RUN/features" "${ORBIT[@]}"

# 3. Orbit renders -> photo-like images with the holes filled
$EDITOR image_editor/generate.py --features "$RUN/features" --reference "$RUN/gaussians/$NAME.png" \
    --lora-dir "$LORA" --output "$RUN/edited"

# 4. Orbit frames -> orbit.mp4: the editor's inputs (render, density = ADD G, reference) and its output
$PYTHON utils/orbit_video.py --run "$RUN"
