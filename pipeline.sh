#!/usr/bin/env bash
# FrameFixer pipeline: re-take a photo the way a professional photographer would have shot it.
# Each run writes to its own folder, experiment/<date_time>/:
#   1. photo                 -> <run>/gaussians/<name>.ply + <name>.png (960x540)    (SHARP, predict_gaussians.py)
#   2. <run>/gaussians/*.png -> <run>/judge/<name>.json: scene, feedback, camera_move (VLM, judge/judge.py)
#   3. .ply + camera_move    -> <run>/features/<map>/reshot.png + cameras.json        (extract_features.py)
#                               judge/camera.py's feedback_to_camera() turns camera_move into new
#                               extrinsics (where the camera stands and points) and intrinsics (focal
#                               length), and the scene is rendered through that camera
#   4. the render            -> <run>/edited/reshot.png, holes filled: the result    (FLUX.2, image_editor/generate.py)
# SHARP runs first so the VLM judges the exact 960x540 crop the cameras are defined in.
# Stages 1 and 3 need the `sharp` conda env (see ml-sharp/README.md), stage 2 the `vlmm` env (vLLM),
# stage 4 the `fluxfill` env (see image_editor/requirements.txt). All need a CUDA GPU:
#   CUDA_VISIBLE_DEVICES=4 bash pipeline.sh [image]      (default sample_image/wild.jpg)
# The orbit video has its own script, orbit.sh.
set -e
cd "$(dirname "$0")"

# Use the ml-sharp submodule code rather than whatever copy is installed in the env.
export PYTHONPATH="$PWD/ml-sharp/src"
PYTHON="conda run --no-capture-output -n sharp python"
VLM="conda run --no-capture-output -n vlmm python"
EDITOR="conda run --no-capture-output -n fluxfill python"
# The editor's fine-tuned weights, and the Hugging Face cache that holds its base model and the VLM.
LORA=/shared/noice2322/FLUX.2-klein-trainer/outputs/lora_dl3dv_density_half_b_cam_l1loss_1000/final
export HF_HOME="${HF_HOME:-/shared/huggingface}"

IMAGE="${1:-sample_image/wild.jpg}"
NAME="$(basename "${IMAGE%.*}")"  # names every output: gaussians/<NAME>.ply, judge/<NAME>.json
RUN="experiment/$(date +%Y-%m-%d_%H-%M-%S)"
mkdir -p "$RUN"
echo "Saving results to $RUN"

# Every stage is timed. The summary prints at the end, also when a stage fails, and goes to
# <run>/timing.txt. The scripts add their own [time] lines (model load vs. inference) to the log.
TIMES=()
CURRENT=""
stage() {  # stage NAME COMMAND...
  CURRENT=$1; local start=$SECONDS
  shift; "$@"
  TIMES+=("$(printf '%-24s %5ds' "$CURRENT" $((SECONDS - start)))"); CURRENT=""
}
summary() {
  {
    echo; echo "Timing, $RUN:"
    for t in "${TIMES[@]}"; do echo "  $t"; done
    [ -n "$CURRENT" ] && echo "  $CURRENT   FAILED"
    printf '  %-24s %5ds\n' "total" "$SECONDS"
  } | tee "$RUN/timing.txt"
}
trap summary EXIT

# 1. Image -> 3D Gaussians (.ply), from the image cut to 960x540: the editor's size and reference photo
stage "1 SHARP" $PYTHON predict_gaussians.py --image "$IMAGE" --resize 960 540 --output "$RUN/gaussians/$NAME.ply"

# 2. The photo SHARP saw -> the VLM's scene description, photographer's feedback, and one better
#    shot as a camera_move (orbit, elevation, distance, shift, roll, zoom)
stage "2 VLM judge" $VLM judge/judge.py "$RUN/gaussians/$NAME.png" --output "$RUN/judge"

# 3. camera_move -> new extrinsics + intrinsics -> render: color, alpha, mask, depth, density and
#    ADD maps for the view `reshot` (and `source`, which fixes the pivot and the depth scale)
stage "3 camera + render" $PYTHON extract_features.py --ply "$RUN/gaussians/$NAME.ply" --output "$RUN/features" \
    --feedback "$RUN/judge/$NAME.json"

# 4. The re-shot render -> a photo-like image, holes and smeared splats repaired
stage "4 FLUX.2" $EDITOR image_editor/generate.py --features "$RUN/features" --reference "$RUN/gaussians/$NAME.png" \
    --lora-dir "$LORA" --output "$RUN/edited"
echo "Result: $RUN/edited/reshot.png (feedback: $RUN/judge/$NAME.json)"
