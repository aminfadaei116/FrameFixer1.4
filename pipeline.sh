#!/usr/bin/env bash
# FrameFixer pipeline: re-take a photo the way a professional photographer would have shot it.
# Each run writes to its own folder, experiment/<date_time>/:
#   1. photo                 -> <run>/gaussians/<name>.ply + <name>.png (960x540)    (SHARP, utils/predict_gaussians.py)
#   2. <run>/gaussians/*.png -> <run>/judge/<name>.json: scene, feedback, camera_move (VLM, judge/judge.py)
#   3. .ply + camera_move    -> <run>/features/<map>/reshot.png + cameras.json        (utils/extract_features.py)
#                               judge/camera.py's feedback_to_camera() turns camera_move into new
#                               extrinsics (where the camera stands and points) and intrinsics (focal
#                               length), and the scene is rendered through that camera
#  3b. optional: the photo   -> <run>/reference/<name>.png + .json, outpainted to a wider lens, as
#                               the editor's reference                         (FLUX.2 base, utils/outpaint_reference.py)
#   4. the render            -> <run>/edited/reshot.png, holes filled: the result    (FLUX.2, image_editor/generate.py)
# SHARP runs first so the VLM judges the exact 960x540 crop the cameras are defined in.
# Stages 1 and 3 need the `sharp` conda env (see ml-sharp/README.md), stage 2 the `vlmm` env (vLLM),
# stages 3b and 4 the `fluxfill` env (see image_editor/requirements.txt). All need a CUDA GPU:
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
stage "1 SHARP" $PYTHON utils/predict_gaussians.py --image "$IMAGE" --resize 960 540 --output "$RUN/gaussians/$NAME.ply"

# 2. The photo SHARP saw -> the VLM's scene description, photographer's feedback, and one better
#    shot as a camera_move (orbit, elevation, distance, shift, roll, zoom)
stage "2 VLM judge" $VLM judge/judge.py "$RUN/gaussians/$NAME.png" --output "$RUN/judge"

# 3. camera_move -> new extrinsics + intrinsics -> render: color, alpha, mask, depth, density and
#    ADD maps for the view `reshot` (and `source`, which fixes the pivot and the depth scale)
stage "3 camera + render" $PYTHON utils/extract_features.py --ply "$RUN/gaussians/$NAME.ply" --output "$RUN/features" \
    --feedback "$RUN/judge/$NAME.json"

# The editor's reference: by default the photo SHARP saw.
REFERENCE=(--reference "$RUN/gaussians/$NAME.png")

# Optional: outpaint the reference with the base FLUX.2 model (no LoRA), so the editor sees more of
# the surroundings: the photo is widened to 1280x720, then scaled back to 960x540 as a wider-lens
# reference (<run>/reference/). Adds about a minute. Comment out these two lines if you don't like
# it; stage 4 then uses the photo as it is.
stage "3b outpaint reference" $EDITOR utils/outpaint_reference.py --image "$RUN/gaussians/$NAME.png" --cameras "$RUN/features/cameras.json" --output "$RUN/reference"
REFERENCE=(--reference "$RUN/reference/$NAME.png" --reference-k "$RUN/reference/$NAME.json")

# 4. The re-shot render -> a photo-like image, holes and smeared splats repaired
stage "4 FLUX.2" $EDITOR image_editor/generate.py --features "$RUN/features" "${REFERENCE[@]}" \
    --lora-dir "$LORA" --output "$RUN/edited"
echo "Result: $RUN/edited/reshot.png (feedback: $RUN/judge/$NAME.json)"
