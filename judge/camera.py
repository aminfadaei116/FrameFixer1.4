"""Judge feedback -> a new camera: the bridge between judge/judge.py and the renderer.

feedback_to_camera() reads the `camera_move` block of a judge JSON and returns the camera to
render the re-shot through, in render/'s conventions (OpenCV axes: x right, y down, z forward,
metres, in the source camera's frame):

    K     intrinsics: the source lens with its focal length scaled by `zoom`
    c2w   extrinsics: 4x4 camera-to-world, where the camera stands and where it points

camera_move is relative to the subject at the centre of the photo: the pivot, d metres straight
ahead (utils/extract_features.py measures d). Fields:

  extrinsics, where the camera stands
    orbit_deg      walk around the subject, still looking at it. + = to the photographer's right
    elevation_deg  raise (+, look down on it) or lower (-, look up at it) on an arc around it
    distance       new distance to the subject / d. < 1 steps closer, > 1 steps back
  extrinsics, where it points
    shift_x        then pan so the picture content slides right (+) / left by that fraction
    shift_y        and tilt so it slides down (+) / up, as a fraction of the frame
    roll_deg       + = the camera's right side down: levels a horizon that falls to the right
  intrinsics, the lens
    zoom           focal length x zoom. > 1 zooms in (narrower), < 1 out (wider: the new edges
                   were never photographed and FLUX.2 has to invent them). The principal point
                   stays at the image centre and the image stays 960x540.

The subject's size in the frame scales by zoom / distance; how it gets there (walking or
zooming) changes the perspective, as it would for a photographer.
"""

from __future__ import annotations

import logging

import numpy as np
from scipy.spatial.transform import Rotation

LOGGER = logging.getLogger("judge.camera")

# Allowed range of every camera_move field. judge.py puts these in the VLM's schema and prompt,
# and feedback_to_camera() clamps to them. The FLUX.2 editor was trained on views up to ~25
# degrees apart, at the source focal length, so larger moves would leave what it has seen.
CAMERA_MOVE = {
    "orbit_deg": (-25, 25),
    "elevation_deg": (-20, 20),
    "distance": (0.6, 1.6),
    "shift_x": (-0.25, 0.25),
    "shift_y": (-0.25, 0.25),
    "roll_deg": (-10, 10),
    "zoom": (0.75, 1.5),
}


def clamp_move(move: dict) -> dict:
    """camera_move's numeric fields as floats, each clamped to its CAMERA_MOVE range."""
    values = {}
    for key, (lo, hi) in CAMERA_MOVE.items():
        value = float(move[key])
        if not lo <= value <= hi:
            LOGGER.warning("camera_move %s %g clamped to [%g, %g]", key, value, lo, hi)
            value = min(max(value, lo), hi)
        values[key] = value
    return values


def look_at(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Camera-to-world of a camera at `eye` looking at `target`, level (no roll)."""
    z = (target - eye) / np.linalg.norm(target - eye)
    x = np.cross([0.0, 1.0, 0.0], z)  # level: the right axis stays horizontal
    x /= np.linalg.norm(x)
    c2w = np.eye(4)
    c2w[:3, :3] = np.stack([x, np.cross(z, x), z], axis=1)
    c2w[:3, 3] = eye
    return c2w


def feedback_to_camera(
    feedback: dict, K: np.ndarray, width: int, height: int, pivot_depth: float
) -> tuple[np.ndarray, np.ndarray, dict]:
    """(K_new, c2w, move): the re-shot camera for a judge JSON (the whole dict, or camera_move).

    K is the source intrinsics (3x3 or 4x4, pixels); K_new has the same shape. move is
    camera_move as applied, after clamping.
    """
    move = clamp_move(feedback.get("camera_move", feedback))

    # Intrinsics: the lens zooms about the image centre.
    K_new = np.array(K, dtype=np.float64, copy=True)
    K_new[0, 0] *= move["zoom"]
    K_new[1, 1] *= move["zoom"]

    # Extrinsics, position: on a sphere around the pivot, looking at it. At rest the camera sits
    # at -z from the pivot; +orbit swings it toward +x, +elevation up (-y).
    o, e = np.radians(move["orbit_deg"]), np.radians(move["elevation_deg"])
    pivot = np.array([0.0, 0.0, pivot_depth])
    direction = np.array([np.sin(o) * np.cos(e), -np.sin(e), -np.cos(o) * np.cos(e)])
    c2w = look_at(pivot + direction * pivot_depth * move["distance"], pivot)

    # Extrinsics, rotation: reframe through the new lens. Content slides right when the camera
    # pans left, down when it tilts up; +roll turns the camera's right side down.
    pan = -np.degrees(np.arctan(move["shift_x"] * width / K_new[0, 0]))
    tilt = np.degrees(np.arctan(move["shift_y"] * height / K_new[1, 1]))
    turn = Rotation.from_euler("YXZ", [pan, tilt, move["roll_deg"]], degrees=True).as_matrix()
    c2w[:3, :3] = c2w[:3, :3] @ turn
    return K_new, c2w, move
