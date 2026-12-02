#!/usr/bin/env bash
# Extreme camera sweeps: orbit.sh's path, but the camera moves one direction at a time out to an
# extreme (zoom out / in, orbit right / left, up / down, always looking at the centre), to see
# where the render and the editor break. Each run writes to its own folder, experiment/<date_time>_extreme/:
#   1. photo                 -> <run>/gaussians/<name>.ply + <name>.png (960x540)  (SHARP, utils/predict_gaussians.py)
#   2. .ply                  -> <run>/features/cameras.json: the pivot, the depth at the image centre
#                                                                                  (utils/extract_features.py)
#      the pivot             -> <run>/extreme_views.txt: one --view per sweep frame (utils/extreme_views.py)
#      .ply + those views    -> <run>/features/<map>/<direction>_XX.png             (utils/extract_features.py)
#   3. sweep renders         -> <run>/edited/<direction>_XX.png, holes filled      (FLUX.2, image_editor/generate.py)
#   4. sweep frames          -> <run>/extreme.mp4 + extreme.jpg (contact sheet)     (utils/extreme_video.py)
# Stages 1, 2 and 4 need the `sharp` conda env, stage 3 the `fluxfill` env. All need a CUDA GPU:
#   CUDA_VISIBLE_DEVICES=4 bash extreme.sh [image]      (default sample_image/wild.jpg)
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
RUN="experiment/$(date +%Y-%m-%d_%H-%M-%S)_extreme"
echo "Saving results to $RUN"

# The sweeps: which directions, how many frames each, and how far each goes. ORBIT is the degrees
# right / left around the pivot, ELEVATION the degrees up / down, FAR and NEAR the camera's distance
# to the pivot / its depth for zoom_out and zoom_in. The editor was trained on views up to ~25 deg
# apart. Every frame also goes through the editor (~16-30 s each), so directions x STEPS sets the run time.
SWEEPS=(--directions zoom_out zoom_in right left up down --steps 5
        --orbit 60 --elevation 45 --far 3 --near 0.3)

# 1. Image -> 3D Gaussians (.ply), from the image cut to 960x540: the editor's size and reference photo
$PYTHON utils/predict_gaussians.py --image "$IMAGE" --resize 960 540 --output "$RUN/gaussians/$NAME.ply"

# 2. The pivot (extract_features.py measures it, through the photo's camera alone), then the sweep
#    cameras around it, then color, alpha, mask, depth, density and ADD maps for every sweep frame
$PYTHON utils/extract_features.py --ply "$RUN/gaussians/$NAME.ply" --output "$RUN/features"
$PYTHON utils/extreme_views.py --cameras "$RUN/features/cameras.json" --output "$RUN/extreme_views.txt" "${SWEEPS[@]}"
VIEWS=()
while read -r -a view; do VIEWS+=(--view "${view[@]}"); done < "$RUN/extreme_views.txt"
$PYTHON utils/extract_features.py --ply "$RUN/gaussians/$NAME.ply" --output "$RUN/features" "${VIEWS[@]}"

# 3. Sweep renders -> photo-like images with the holes filled
$EDITOR image_editor/generate.py --features "$RUN/features" --reference "$RUN/gaussians/$NAME.png" \
    --lora-dir "$LORA" --output "$RUN/edited"

# 4. Sweep frames -> extreme.mp4 and extreme.jpg: the editor's inputs (render, density = ADD G,
#    reference) and its output, every direction from the photo's camera to its extreme
$PYTHON utils/extreme_video.py --run "$RUN"
echo "Result: $RUN/extreme.mp4 and $RUN/extreme.jpg"
