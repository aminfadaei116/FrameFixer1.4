"""Feature maps of a 3D Gaussian cloud seen through one camera.

Taken from FrameFixer1.2 (`pipeline/render3dgs*.py`, `pipeline/utils/{depth,density}.py`,
`pipeline/fluxEdit.py`) so the maps come out in the same encodings as that repo's dataset.
Functions only: the caller loads the cloud, picks the camera and writes the files.

    render    camera matrices, the rasterizer, colour, alpha, hole mask
    depth     metric depth, its turbo colormap, the raw float map
    density   opacity mass per m^3 of every Gaussian, its turbo map + colorbar, the green field
    add       depth / density / alpha packed into one RGB image (the "ADD" map)

Typical use on a SHARP .ply, through the camera it was reconstructed from:

    from sharp.utils.gaussians import load_ply
    from sharp.utils.io import save_image
    from render import add, density, depth, render

    gaussians, metadata = load_ply(Path("experiment/gaussians/wild.ply"))
    gaussians = gaussians.to("cuda")
    renderer = render.build_renderer(device="cuda")
    view, K, W, H = render.source_camera(metadata)

    rendering = render.render_view(renderer, gaussians, view, K, W, H)
    save_image(render.color_image(rendering), out / "color" / "wild.png")
    save_image(render.alpha_image(rendering), out / "alpha" / "wild.png")

    d = density.volumetric_density(gaussians)                  # once per cloud
    low, high = density.log_density_range(d)                   # pin to share a scale
    green = density.recolor(gaussians, density.green_colors(density.normalize_density(d, low, high)))
    density_rendering = render.render_view(renderer, green, view, K, W, H)
    add_map, depth_max = add.pack_add(rendering, density_rendering)
    save_image(add_map, out / "ADD" / "wild.png")

1.2 wrote one folder per map, keyed by the frame's stem (`<out>/<map>/<stem>.png`), raw float
maps as `<stem>.npy` beside their PNG, and `density/colorbar.png` once per run.

Importing the package puts ml-sharp/src at the front of sys.path, so the submodule's `sharp`
wins over any installed copy -- the same thing pipeline.sh does with PYTHONPATH.
"""

import sys
from pathlib import Path

_SHARP_SRC = str(Path(__file__).resolve().parents[1] / "ml-sharp" / "src")
if _SHARP_SRC not in sys.path:
    sys.path.insert(0, _SHARP_SRC)
