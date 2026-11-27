#!/usr/bin/env bash
# FrameFixer pipeline.
#   Input : wild.jpg (single image)
#   Output: experiment/gaussians/wild.ply (3D Gaussian Splat)
# Requires the `sharp` conda env (see ml-sharp/README.md).
set -e
cd "$(dirname "$0")"

# Use the ml-sharp submodule code rather than whatever copy is installed in the env.
export PYTHONPATH="$PWD/ml-sharp/src"

# 1. Image -> 3D Gaussians (.ply) with SHARP
conda run --no-capture-output -n sharp \
    sharp predict -i wild.jpg -o experiment/gaussians
