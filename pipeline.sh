#!/usr/bin/env bash
# FrameFixer pipeline, four stages. Each run writes to its own folder, experiment/<date_time>/:
#   1. wild.jpg              -> <run>/gaussians/wild.ply + wild.png (960x540)  (SHARP, predict_gaussians.py)
#   2. <run>/gaussians/*.ply -> <run>/features/<map>/<view>.png              (render/, extract_features.py)
#   3. novel-view renders    -> <run>/edited/<view>.png, holes filled         (FLUX.2, image_editor/generate.py)
#   4. orbit frames          -> <run>/orbit.mp4, render | edited              (orbit_video.py)
# Stages 1, 2 and 4 need the `sharp` conda env (see ml-sharp/README.md), stage 3 the `fluxfill` env
# (see image_editor/requirements.txt). All need a CUDA GPU: CUDA_VISIBLE_DEVICES=4 bash pipeline.sh
set -e
cd "$(dirname "$0")"

# Use the ml-sharp submodule code rather than whatever copy is installed in the env.
export PYTHONPATH="$PWD/ml-sharp/src"
PYTHON="conda run --no-capture-output -n sharp python"
EDITOR="conda run --no-capture-output -n fluxfill python"
# The editor's fine-tuned weights, and the Hugging Face cache that holds its base model.
LORA=/shared/noice2322/FLUX.2-klein-trainer/outputs/lora_dl3dv_density_half_b_cam_l1loss_1000/final
export HF_HOME="${HF_HOME:-/shared/huggingface}"

IMAGE=wild.jpg
NAME="${IMAGE%.*}"
RUN="experiment/$(date +%Y-%m-%d_%H-%M-%S)"
echo "Saving results to $RUN"

# Novel views, rendered next to the source view. Relative to the source camera:
#         NAME          TX  TY  TZ (metres: x right, y down, z forward)  YAW PITCH ROLL (degrees)
# The editor was trained on views up to ~25 degrees apart, with |c| about 0.07-0.32 (stage 3 prints it).
VIEWS=(
  --view  right_30cm    0.3 0   0                                         0   0     0
  --view  turn_left_10  0   0   0                                        -10  0     0
)

# Helical orbit: DEGREES TURNS FORWARD FRAMES. The camera circles the line of sight DEGREES
# off-axis (seen from the scene's median depth) TURNS times, moving FORWARD x that depth toward
# it, always looking at it. Every frame also goes through the editor (~16-30 s each), so FRAMES
# sets the run time.
ORBIT=(--orbit 10 1 0.15 16)

# 1. Image -> 3D Gaussians (.ply), from the image cut to 960x540: the editor's size and reference photo
$PYTHON predict_gaussians.py --image "$IMAGE" --resize 960 540 --output "$RUN/gaussians/$NAME.ply"

# 2. 3D Gaussians -> color, alpha, mask, depth, density and ADD maps for every view and orbit frame
$PYTHON extract_features.py --ply "$RUN/gaussians/$NAME.ply" --output "$RUN/features" "${VIEWS[@]}" "${ORBIT[@]}"

# 3. Novel-view renders (orbit frames included) -> photo-like images with the holes filled
$EDITOR image_editor/generate.py --features "$RUN/features" --reference "$RUN/gaussians/$NAME.png" \
    --lora-dir "$LORA" --output "$RUN/edited"

# 4. Orbit frames -> orbit.mp4, the raw render next to the edited image
$PYTHON orbit_video.py --run "$RUN"
