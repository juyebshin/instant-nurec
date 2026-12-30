#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Orbit video of a viewer scene (``tools/viewer.py``) frozen at one time: a virtual camera above the ego circles it
and looks at it, a "god's eye" view of the car's surroundings.

The Gaussians go through the viewer's own ``Scene`` and ``Renderer``: render mode, ISP camera, class filter, and every
dynamic layer at ``--t``. The viewer's ego markers are drawn over them as the viewer draws them: the ego trajectory
(a 0.15 m line, the part driven by ``--t`` orange, the rest grey) and the ego at ``--t`` as a box (opacity 0.6) with
its axes. The Gaussians hide the markers where they are in front, as the viewer's "frustums behind geometry" option
does. Context-camera frustums are not drawn. With ``--index <log.pkl>`` (the log's PMT index), each camera's image
nearest ``--t`` is saved beside the video. With ``--t-end``, time runs from ``--t`` to ``--t-end`` over the video
instead: the Gaussians, the ego markers and the orbit centre (the ego) move with it; with ``--index`` too, each
camera's video (the image nearest each orbit frame's time) is written as well, frame for frame with ``orbit.mp4``.
``--cameras-only`` writes the camera images / videos alone, into a folder that may hold the orbit already.

    CUDA_VISIBLE_DEVICES=0 python tools/orbit_video.py <scene>.ply --t 3 --hide-classes 0 --out <dir>

``--t`` is the viewer's time slider: seconds after the scene's first context frame.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import shutil
import subprocess
import sys
import time

from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2
import numpy as np
import nvdiffrast.torch as dr
import torch
import viewer as V  # tools/viewer.py; sets the gsplat toolchain defaults before Renderer imports gsplat


AXES_COLORS = ((204, 0, 0), (0, 204, 0), (0, 0, 204))  # viser's frame axes (0xcc0000, 0x00cc00, 0x0000cc)
ORIGIN_COLOR = (236, 236, 0)  # viser's frame origin sphere (radius 2 x axes radius)
EGO_AXES_LENGTH, EGO_AXES_RADIUS = 2.5, 0.08  # viewer._add_ego
EGO_BOX_COLOR, EGO_BOX_OPACITY = (255, 60, 60), 0.6
TRAJECTORY_WIDTH, TRAJECTORY_LIFT = 0.15, 0.05  # viewer: line thickness [m], lifted just above the road
MOSAIC = (("ring_side_left", "ring_front_left", "ring_front_center", "ring_front_right", "ring_side_right"),
          ("ring_rear_left", "ring_rear_right"))


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """OpenCV camera-to-world (x right, y down, z forward) at ``eye`` looking at ``target``."""
    f = (target - eye) / np.linalg.norm(target - eye)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = r, np.cross(f, r), f, eye
    return c2w


def _perpendicular(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = axis / np.linalg.norm(axis)
    u = np.cross(a, [0.0, 0.0, 1.0] if abs(a[2]) < 0.9 else [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    return u, np.cross(a, u)


def tube(a: np.ndarray, b: np.ndarray, radius: float, color, n: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """A cylinder from ``a`` to ``b`` as a triangle soup (vertices [3M, 3], colours [3M, 3])."""
    u, v = _perpendicular(b - a)
    ang = np.linspace(0.0, 2 * np.pi, n + 1)
    ring = radius * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v)
    a_k, b_k = a + ring, b + ring
    tris = np.concatenate([np.stack([a_k[:-1], b_k[:-1], b_k[1:]], 1), np.stack([a_k[:-1], b_k[1:], a_k[1:]], 1)])
    return tris.reshape(-1, 3), np.tile(np.asarray(color, float), (len(tris) * 3, 1))


def sphere(c: np.ndarray, radius: float, color, n: int = 12) -> tuple[np.ndarray, np.ndarray]:
    th, ph = np.linspace(0, np.pi, n + 1), np.linspace(0, 2 * np.pi, 2 * n + 1)
    p = c + radius * np.stack([np.sin(th)[:, None] * np.cos(ph), np.sin(th)[:, None] * np.sin(ph),
                               np.cos(th)[:, None] * np.ones_like(ph)], -1)
    tris = np.concatenate([np.stack([p[:-1, :-1], p[1:, :-1], p[1:, 1:]], -2).reshape(-1, 3, 3),
                           np.stack([p[:-1, :-1], p[1:, 1:], p[:-1, 1:]], -2).reshape(-1, 3, 3)])
    return tris.reshape(-1, 3), np.tile(np.asarray(color, float), (len(tris) * 3, 1))


def ribbon(points: np.ndarray, colors: np.ndarray, width: float, eye: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Line segments ``points[i] -> points[i + 1]`` as camera-facing strips ``width`` wide (a world-unit line, as
    viser's line segments); ``colors`` per segment."""
    a, b = points[:-1], points[1:]
    side = np.cross(b - a, 0.5 * (a + b) - eye)
    side *= 0.5 * width / np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9)
    tris = np.concatenate([np.stack([a - side, a + side, b + side], 1), np.stack([a - side, b + side, b - side], 1)])
    return tris.reshape(-1, 3), np.repeat(np.concatenate([colors, colors]), 3, axis=0).astype(float)


def box_front(T: np.ndarray, centre, dims, color, eye: np.ndarray, light: np.ndarray):
    """The faces of a box (``T`` box frame -> world) that face ``eye``, flat shaded (viser's box is a standard
    material with flat shading, front faces only)."""
    tris, cols = [], []
    half = 0.5 * np.asarray(dims)
    for axis in range(3):
        for sign in (-1.0, 1.0):
            n = np.zeros(3)
            n[axis] = sign
            u, v = np.eye(3)[(axis + 1) % 3], np.eye(3)[(axis + 2) % 3]
            q = [np.asarray(centre) + n * half + su * u * half + sv * v * half
                 for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            q = np.asarray(q) @ T[:3, :3].T + T[:3, 3]
            n_w = T[:3, :3] @ n
            if n_w @ (q.mean(0) - eye) >= 0:  # back face
                continue
            shade = 0.35 + 0.65 * max(0.0, float(n_w @ light))
            tris += [q[[0, 1, 2]], q[[0, 2, 3]]]
            cols += [np.asarray(color, float) * shade] * 6
    return np.concatenate(tris).reshape(-1, 3), np.asarray(cols)


class Overlay:
    """Triangle soups rasterised with nvdiffrast at the Gaussian render's camera, depth-tested against it."""

    def __init__(self, device: torch.device, near: float, far: float = 1e4):
        self.ctx, self.device, self.near, self.far = dr.RasterizeCudaContext(device=device), device, near, far

    def raster(self, verts: np.ndarray, colors: np.ndarray, c2w: np.ndarray, K: np.ndarray, wh: tuple[int, int]):
        """-> (colour [H, W, 3] in 0..1, camera z [H, W], covered [H, W])."""
        w, h = wh
        w2c = np.linalg.inv(c2w)
        pc = torch.as_tensor(verts @ w2c[:3, :3].T + w2c[:3, 3], dtype=torch.float32, device=self.device)
        x, y, z = pc.unbind(-1)
        n, f = self.near, self.far
        clip = torch.stack([2 * K[0, 0] / w * x + (2 * K[0, 2] / w - 1) * z,  # image row v <-> ndc y = 2v/h - 1
                            2 * K[1, 1] / h * y + (2 * K[1, 2] / h - 1) * z,
                            (f + n) / (f - n) * z - 2 * f * n / (f - n), z], -1)
        tri = torch.arange(len(verts), dtype=torch.int32, device=self.device).reshape(-1, 3)
        rast, _ = dr.rasterize(self.ctx, clip[None].contiguous(), tri, (h, w))
        attr = torch.cat([torch.as_tensor(colors / 255.0, dtype=torch.float32, device=self.device), z[:, None]], -1)
        out, _ = dr.interpolate(attr[None].contiguous(), rast, tri)
        return out[0, ..., :3], out[0, ..., 3], rast[0, ..., 3] > 0


def ffmpeg_writer(path: Path, wh: tuple[int, int], fps: int) -> subprocess.Popen:
    """H.264 (yuv420p, crf 18) from RGB24 frames of size ``wh`` (even) on stdin."""
    return subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{wh[0]}x{wh[1]}",
         "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)


def close(writer: subprocess.Popen) -> None:
    writer.stdin.close()
    if writer.wait() != 0:
        sys.exit("ffmpeg failed")


def label(im: np.ndarray, text: str, scale: float = 0.6) -> None:
    k = scale / 0.6
    cv2.putText(im, text, (round(8 * k), round(24 * k)), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255),
                round(2 * k), cv2.LINE_AA)


def nearest(frames: list[dict], t_us: int) -> tuple[str, int]:
    """(image path, stamp) of the index frame nearest ``t_us``."""
    stamps = np.array([int(f["t_us"]) for f in frames])
    j = int(np.abs(stamps - t_us).argmin())
    return frames[j]["img"], int(stamps[j])


def mosaic(images: dict[str, np.ndarray], labels: dict[str, str], height: int = 400, even: bool = False):
    """The cameras tiled (MOSAIC rows, each image ``height`` tall, rows centred), labelled; ``even``: even width."""
    rows = []
    for names in MOSAIC:
        tiles = []
        for cam in (c for c in names if c in images):
            im = images[cam]
            im = cv2.resize(im, (round(im.shape[1] * height / im.shape[0]), height), interpolation=cv2.INTER_AREA)
            label(im, labels[cam])
            tiles.append(im)
        if tiles:
            rows.append(np.concatenate(tiles, 1))
    if not rows:
        return None
    width = max(r.shape[1] for r in rows)
    width += width % 2 if even else 0
    rows = [cv2.copyMakeBorder(r, 0, 0, (width - r.shape[1]) // 2, width - r.shape[1] - (width - r.shape[1]) // 2,
                               cv2.BORDER_CONSTANT) for r in rows]
    return np.concatenate(rows, 0)


def camera_images(index: dict, t_us: int, out: Path) -> dict:
    """Copy each camera's image nearest ``t_us`` to ``out/cameras/`` and tile them into ``out/cameras.jpg``."""
    (out / "cameras").mkdir()
    picked = {}
    for cam, frames in index["frames"].items():
        img, stamp = nearest(frames, t_us)
        shutil.copyfile(img, out / "cameras" / f"{cam}.jpg")
        picked[cam] = {"img": img, "t_us": stamp, "dt_ms": (stamp - t_us) / 1e3}
    tiled = mosaic({cam: cv2.imread(str(out / "cameras" / f"{cam}.jpg")) for cam in picked},
                   {cam: f"{cam}  {p['dt_ms']:+.0f} ms" for cam, p in picked.items()})
    if tiled is not None:
        cv2.imwrite(str(out / "cameras.jpg"), tiled, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return picked


def camera_videos(index: dict, times: list[int], t0: int, fps: int, out: Path) -> dict:
    """Each camera's image nearest each orbit frame's time: ``out/cameras/<camera>.mp4`` at the camera's size and
    the tiled ``out/cameras.mp4``, frame k of each = ``orbit.mp4``'s frame k; labelled with the image's own time
    (s after the first context frame). -> distinct images used per camera."""
    writers, tiled_writer, last, used = {}, None, {}, {}
    for t in times:
        images, labels = {}, {}
        for cam, frames in index["frames"].items():
            img, stamp = nearest(frames, t)
            if last.get(cam, (None,))[0] != img:
                last[cam] = (img, cv2.imread(img))
            images[cam], labels[cam] = last[cam][1], f"{cam}  {(stamp - t0) / 1e6:.2f} s"
            used.setdefault(cam, set()).add(stamp)
            full = images[cam][: images[cam].shape[0] // 2 * 2, : images[cam].shape[1] // 2 * 2].copy()
            label(full, labels[cam], 1.5)
            if cam not in writers:
                writers[cam] = ffmpeg_writer(out / "cameras" / f"{cam}.mp4", (full.shape[1], full.shape[0]), fps)
            writers[cam].stdin.write(full[..., ::-1].tobytes())
        tiled = mosaic(images, labels, even=True)
        if tiled_writer is None:
            tiled_writer = ffmpeg_writer(out / "cameras.mp4", (tiled.shape[1], tiled.shape[0]), fps)
        tiled_writer.stdin.write(tiled[..., ::-1].tobytes())
    for writer in (*writers.values(), tiled_writer):
        close(writer)
    return {cam: len(stamps) for cam, stamps in used.items()}


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ply", type=Path, help="a scene tools/viewer.py opens (with its .cameras.npz: ego poses)")
    ap.add_argument("--out", type=Path, required=True, help="a new folder: orbit.mp4, stills, orbit.json")
    ap.add_argument("--t", type=float, default=0.0, help="time [s] after the first context frame (viewer slider)")
    ap.add_argument("--t-end", type=float, default=None, help="run time from --t to this over the video, the orbit "
                    "following the ego; default: frozen at --t")
    ap.add_argument("--hide-classes", type=int, nargs="*", default=[], help="semantic classes to leave out (viewer "
                    "class checkboxes); hiding MOVABLE also hides the dynamic layers")
    ap.add_argument("--mode", default="rgb", choices=("rgb", "rgb (no sky)", "semantic", "depth", "opacity"))
    ap.add_argument("--isp", default=None, help="ISP camera (affine); default the viewer's, the first in .sky.npz")
    ap.add_argument("--radius", type=float, default=14.0, help="horizontal distance to the orbit centre [m]")
    ap.add_argument("--height", type=float, default=9.0, help="camera height above the orbit centre [m]")
    ap.add_argument("--fov-deg", type=float, default=50.0, help="vertical field of view")
    ap.add_argument("--start-deg", type=float, default=180.0, help="first camera bearing from the ego heading "
                    "(180: behind the ego), counter-clockwise seen from above")
    ap.add_argument("--turns", type=float, default=1.0)
    ap.add_argument("--seconds", type=float, default=None, help="video length; default 12, or real time "
                    "(--t-end - --t) with --t-end")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--wh", type=int, nargs=2, default=(1280, 720))
    ap.add_argument("--near", type=float, default=0.2)
    ap.add_argument("--ssaa", type=int, default=2, help="supersampling of the markers (anti-aliasing)")
    ap.add_argument("--depth-bias", type=float, default=0.25, help="markers within this of the Gaussians' depth "
                    "[m] stay visible (the trajectory lies on the road)")
    ap.add_argument("--index", type=Path, help="the log's PMT index pickle: save each camera's image nearest --t "
                    "(and with --t-end its video, frame for frame with the orbit)")
    ap.add_argument("--cameras-only", action="store_true", help="write the --index camera images (and videos) "
                    "alone, no render; --out may exist (holding the orbit already)")
    ap.add_argument("--label", default="", help="text in the top-left corner")
    ap.add_argument("--stills-only", action="store_true", help="the four quarter-turn stills, no video")
    args = ap.parse_args()
    if not args.ply.with_suffix(".cameras.npz").exists():
        sys.exit("no ego poses (.cameras.npz) next to the PLY")
    t0 = int(np.load(args.ply.with_suffix(".cameras.npz"))["timestamps_us"].min())  # viewer.Scene.t0
    t_us = t0 + round(args.t * 1e6)
    t_end_us = None if args.t_end is None else t0 + round(args.t_end * 1e6)
    seconds = args.seconds or (12.0 if args.t_end is None else args.t_end - args.t)
    n = max(1, round(seconds * args.fps))
    bearings = [args.start_deg + 360.0 * args.turns * k / n for k in range(n)]
    times = [t_us if t_end_us is None else t_us + round((t_end_us - t_us) * k / max(n - 1, 1)) for k in range(n)]
    index = None
    if args.index is not None:
        with open(args.index, "rb") as fh:
            index = pickle.load(fh)

    def cameras(meta: dict) -> None:
        meta["camera_images"] = camera_images(index, t_us, args.out)
        if t_end_us is not None:
            meta["camera_videos"] = {"frames": n, "fps": args.fps,
                                     "images_per_camera": camera_videos(index, times, t0, args.fps, args.out)}

    if args.cameras_only:
        if index is None:
            sys.exit("--cameras-only needs --index")
        if (args.out / "cameras.json").exists():
            sys.exit(f"{args.out / 'cameras.json'} exists; refusing to overwrite")
        args.out.mkdir(parents=True, exist_ok=True)
        meta = {"index": str(args.index), "t_us": t_us, "t_end_us": t_end_us, "t0_us": t0}
        cameras(meta)
        (args.out / "cameras.json").write_text(json.dumps(meta, indent=1))
        print(f"done: camera images{'' if t_end_us is None else ' and videos'} in {args.out}", flush=True)
        return
    if args.out.exists():
        sys.exit(f"{args.out} exists; refusing to overwrite")

    device = torch.device("cuda")
    start = time.time()
    scene = V.Scene(args.ply, device)
    assert scene.t0 == t0 and scene.ego_t is not None
    renderer = V.Renderer(scene)
    hidden = set(args.hide_classes)
    renderer.set_classes(set(range(256)) - hidden)
    renderer.show_movable = int(V.KelvinSemanticClass.MOVABLE) not in hidden
    isp = args.isp or scene.affine_names[0]
    affine_index = scene.affine_names.index(isp) if scene.affine is not None else -1
    print(f"loaded {args.ply.name} in {time.time() - start:.0f} s; t = {args.t} s ({t_us} us)"
          f"{'' if args.t_end is None else f' to {args.t_end} s'}, ISP {isp}, hidden classes {sorted(hidden)}",
          flush=True)

    up = np.array([0.0, 0.0, 1.0])  # the viewer's up direction (+z)
    keep = np.unique(np.linspace(0, len(scene.ego_t) - 1, min(len(scene.ego_t), 1500)).round().astype(int))
    line_t = scene.ego_t[keep]
    line_p = scene.ego_T[keep, :3, 3] + TRAJECTORY_LIFT * up

    def ego_at(t: int) -> dict:
        """The orbit (around the ego box centre, bearing from the ego heading in the horizontal plane) and the
        viewer's ego markers (Viewer._add_ego / update_ego) at ``t``."""
        T_ego = scene.ego_pose(t)
        heading = T_ego[:3, 0] - (T_ego[:3, 0] @ up) * up
        heading /= np.linalg.norm(heading)
        left = np.cross(up, heading)
        light = up + 0.6 * heading + 0.3 * left  # fixed to the ego: the box's faces shade apart as the camera turns
        axes, axes_c = [], []
        for i in range(3):
            v_, c_ = tube(T_ego[:3, 3], T_ego[:3, 3] + EGO_AXES_LENGTH * T_ego[:3, i], EGO_AXES_RADIUS, AXES_COLORS[i])
            axes.append(v_)
            axes_c.append(c_)
        v_, c_ = sphere(T_ego[:3, 3], 2 * EGO_AXES_RADIUS, ORIGIN_COLOR)
        return {"T": T_ego, "centre": T_ego[:3, :3] @ np.asarray(V.Viewer.EGO_BOX_CENTRE) + T_ego[:3, 3],
                "heading": heading, "left": left, "light": light / np.linalg.norm(light),
                "line_c": np.where((line_t[1:] <= t)[:, None], np.array(V.Viewer.PAST), np.array(V.Viewer.FUTURE)),
                "axes": np.concatenate([*axes, v_]), "axes_c": np.concatenate([*axes_c, c_])}

    w, h = args.wh
    f = 0.5 * h / math.tan(0.5 * math.radians(args.fov_deg))
    K = np.array([[f, 0.0, 0.5 * w], [0.0, f, 0.5 * h], [0.0, 0.0, 1.0]])
    s = args.ssaa
    K_s = np.diag([s, s, 1.0]) @ K

    overlay = Overlay(device, args.near)

    def frame(bearing_deg: float, t: int) -> np.ndarray:
        e = ego_at(t)
        b = math.radians(bearing_deg)
        eye = e["centre"] + args.radius * (math.cos(b) * e["heading"] + math.sin(b) * e["left"]) + args.height * up
        c2w = look_at(eye, e["centre"], up)
        image, z = renderer.render(c2w, K, (w, h), mode=args.mode, t_us=t, affine_index=affine_index,
                                   dynamic=True, near=args.near, with_depth=True)
        zg = torch.as_tensor(z, device=device).repeat_interleave(s, 0).repeat_interleave(s, 1)
        rv, rc = ribbon(line_p, e["line_c"], TRAJECTORY_WIDTH, eye)
        oc, oz, om = overlay.raster(np.concatenate([rv, e["axes"]]), np.concatenate([rc, e["axes_c"]]), c2w, K_s,
                                    (w * s, h * s))
        visible = om & (oz < zg + args.depth_bias)
        colour, alpha = torch.where(visible[..., None], oc, 0.0), visible.float()
        bv, bc = box_front(e["T"], V.Viewer.EGO_BOX_CENTRE, V.Viewer.EGO_BOX, EGO_BOX_COLOR, eye, e["light"])
        if len(bv):
            boc, boz, bom = overlay.raster(bv, bc, c2w, K_s, (w * s, h * s))
            box = bom & (boz < torch.where(visible, oz, zg + args.depth_bias))
            a = EGO_BOX_OPACITY
            colour = torch.where(box[..., None], a * boc + (1 - a) * colour, colour)
            alpha = torch.where(box, a + (1 - a) * alpha, alpha)
        pool = lambda x: torch.nn.functional.avg_pool2d(x.permute(2, 0, 1)[None], s)[0].permute(1, 2, 0)
        colour, alpha = pool(colour), pool(alpha[..., None])
        out = torch.as_tensor(image, device=device).float() / 255.0 * (1 - alpha) + colour
        out = (out.clamp(0, 1) * 255).byte().cpu().numpy()
        if args.label:
            cv2.putText(out, args.label, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        return out

    args.out.mkdir(parents=True)
    still_at = {round(k * n / 4) for k in range(4)}
    writer = None
    if not args.stills_only:
        writer = ffmpeg_writer(args.out / "orbit.mp4", (w, h), args.fps)
    start = time.time()
    for k, (bearing, t) in enumerate(zip(bearings, times, strict=True)):
        if writer is None and k not in still_at:
            continue
        rgb = frame(bearing, t)
        if k in still_at:
            at = "" if t_end_us is None else f"_t{(t - scene.t0) / 1e6:.2f}s"
            cv2.imwrite(str(args.out / f"still_{round(bearing - args.start_deg):03d}deg{at}.jpg"), rgb[..., ::-1],
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
        if writer is not None:
            writer.stdin.write(rgb.tobytes())
        if k % 60 == 0:
            print(f"frame {k}/{n}  {time.time() - start:.0f} s", flush=True)
    if writer is not None:
        close(writer)

    meta = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    meta.update(t_us=t_us, t_end_us=t_end_us, t0_us=scene.t0, isp=isp, seconds=seconds,
                orbit_centre=ego_at(t_us)["centre"].tolist(), K=K.tolist(), frames=n)
    if index is not None:
        cameras(meta)
    (args.out / "orbit.json").write_text(json.dumps(meta, indent=1))
    print(f"done: {args.out} ({time.time() - start:.0f} s render)", flush=True)


if __name__ == "__main__":
    main()
