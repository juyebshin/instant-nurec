"""Per-frame predictions of the model, before any merge: for every context frame of one camera, its input image, the
semantic class the model predicts for each pixel (argmax) and the ray distance it predicts for each pixel.

The chunks, frames and weights are those of ``run_inference.py`` given the same arguments, which go after ``--``.
Only the model's static heads (``KelvinStaticCore``) run, once per chunk. Their per-pixel outputs are what the
exported Gaussians are made from: one Gaussian per pixel, at that distance along the pixel's ray. This is before the
sky / ego opacity mask, the density prune, the dynamic split and the merge.

    python tools/predict_frames.py --out <dir> [--camera CAM_F0] -- --model pa-multiview --checkpoint <ckpt> \\
        --index-path <log.pkl> --camera-id CAM_F0 --camera-id CAM_L0 --camera-id CAM_R0 --n-frames 18 \\
        --max-frame-gap-us 500000 --max-chunks 20 --output-dir outputs/predict

``--output-dir`` is required by the CLI's parser, but nothing is written there. Writes, per context frame of
``--camera``, ``<dir>/{input,semantic,depth}/<t_us>_c<chunk>.png``, and ``<dir>/pred.mp4``: the three side by side,
in time order, at the context frames' rate, labelled with the time since the first context frame, the chunk and the
frame's place in it. Semantic uses the viewer's palette (OTHERS gray, SKY steel blue, ROAD purple, MOVABLE blue, EGO
near-black). Depth is ``render_frames.colorize_depth`` (turbo, log over ``--depth-range``, red = near) on every
pixel, sky included. One log at a time.
"""

from __future__ import annotations

import argparse
import sys

from pathlib import Path

import cv2
import numpy as np
import torch

from PIL import Image


sys.path.insert(0, str(Path(__file__).resolve().parent))
import viewer as V  # first: sets the gsplat build env

from render_frames import colorize_depth

import instant_nurec.datasets  # noqa: F401  (populates the dataset registry)
import instant_nurec.model as systems
import instant_nurec.predict.run as prun

from instant_nurec import cli
from instant_nurec.predict.render_video import encode_video
from instant_nurec.utils.misc import unpack_optional


PALETTE = np.zeros((256, 3), np.uint8)
for _cls, _rgb in V.PALETTE.items():
    PALETTE[int(_cls)] = _rgb


def label(image: np.ndarray, text: str) -> np.ndarray:
    image = image.copy()
    for color, thickness in (((0, 0, 0), 3), ((255, 255, 255), 1)):
        cv2.putText(image, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, thickness, cv2.LINE_AA)
    return image


def main() -> None:
    argv = sys.argv[1:]
    if "--" not in argv:
        raise SystemExit(__doc__)
    split = argv.index("--")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--camera", default="CAM_F0", help="the context camera whose frames are written")
    p.add_argument("--depth-range", type=float, nargs=2, default=(2.0, 400.0), metavar=("NEAR", "FAR"),
                   help="metres at the two ends of the depth colour scale (log)")
    args = p.parse_args(argv[:split])

    captured = {}  # the CLI's config, as run_inference.py would run it
    prun.run_predict = lambda config: captured.setdefault("config", config)
    cli.main(argv[split + 1:])
    config = captured["config"]
    prun._seed_everything(config.seed)
    device = torch.device("cuda")
    system = systems.make(config).to(device).eval()
    loader = system.datamodule.predict_dataloader()
    if len(loader) != 1:
        raise SystemExit(f"one log at a time: the arguments resolve to {len(loader)} predict batches")
    batch = next(iter(loader)).to(device)
    batch.maybe_compute_rendering_data(device=device)  # rays and poses, as GaussiansInstantNuRecSystem.predict_step
    model = system.model

    for name in ("input", "semantic", "depth"):
        (args.out / name).mkdir(parents=True, exist_ok=True)
    frames = []  # (t_us, chunk, frame in chunk, frames in chunk, stacked uint8 image)
    n_chunks = len(batch.context)
    with torch.inference_mode():
        for c, context in enumerate(batch.context):
            tensors = model._extract_tensors(context)
            output = model.static_core(*tensors)
            if output.positions.dim() != 5:
                raise SystemExit("pixel-aligned profiles only (pa-front, pa-multiview)")
            rays = tensors[3]
            distance = (output.positions[0] - rays[0, ..., :3]).norm(dim=-1).float().cpu().numpy()  # (V, H, W) m
            semantic = output.semantic_class[0].to(torch.uint8).cpu().numpy()  # (V, H, W)
            camera = unpack_optional(context.data.camera)
            rendering = unpack_optional(unpack_optional(context.rendering).camera)
            rgb = unpack_optional(camera.labels.rgb)  # (V, H, W, 3) in [0, 1]
            names = {cal.unique_sensor_idx: name
                     for name, cal in unpack_optional(batch.context_rig)[c].camera_calibrations.items()}
            stamps = rendering.timestamps_startend_us_cpu[:, 1]
            views = sorted((int(stamps[v]), v) for v, meta in enumerate(camera.meta)
                           if names[meta.unique_sensor_idx] == args.camera)
            if not views:
                raise SystemExit(f"{args.camera} is not a context camera ({sorted(set(names.values()))})")
            for j, (t, v) in enumerate(views):
                panels = [
                    rgb[v].clamp(0, 1).mul(255.0).round().to(torch.uint8).cpu().numpy(),
                    PALETTE[semantic[v]],
                    colorize_depth(distance[v], np.ones_like(distance[v], bool), tuple(args.depth_range)),
                ]
                for name, panel in zip(("input", "semantic", "depth"), panels):
                    Image.fromarray(panel).save(args.out / name / f"{t}_c{c:02d}.png")
                frames.append((t, c, j, len(views), np.concatenate(panels, 1)))
            sky = float(np.mean(semantic[[v for _, v in views]] == int(V.KelvinSemanticClass.SKY)))
            print(f"chunk {c + 1}/{n_chunks}: {len(views)} {args.camera} frames, t {views[0][0]} .. {views[-1][0]}, "
                  f"median distance {np.median(distance[[v for _, v in views]]):.1f} m, SKY {sky:.1%}", flush=True)

    frames.sort(key=lambda f: (f[0], f[1]))
    times = np.unique([f[0] for f in frames])
    fps = 1e6 / float(np.median(np.diff(times))) if len(times) > 1 else 1.0
    h, w = frames[0][4].shape[:2]
    path = args.out / "pred.mp4"
    n = encode_video((label(image, f"t +{(t - times[0]) / 1e6:.1f} s  chunk {c + 1}/{n_chunks}  frame {j + 1}/{m}")
                      for t, c, j, m, image in frames), width=w, height=h, fps=fps, path=path)
    print(f"wrote {n} frames ({fps:.2f} fps) and {path}", flush=True)


if __name__ == "__main__":
    main()
