"""B3: SAM3 labels lifted onto the replayed B0 Gaussians (G-05b plan Step 5; Step 3(d) round trip with --labels b0).

Two histograms per scene, both from the same images (every context frame of every window, native resolution):
- ``own`` (B-own, primary): each window's full exported Gaussian set (static + its dynamic layer) is lifted with its
  own 48 context images; the histograms of the Gaussians that survive the ownership merge are carried into the
  merged order (``merge_replay.py``'s ``static_src_index``). Under ownership pruning nothing is added across windows.
- ``all`` (B-all, ablation): the merged static set is lifted with every context image of the log, each image once (a
  keyframe shared by the shifted last window and the one before it adds to the static histogram once); window w's
  dynamic Gaussians take part in all of window w's images, shared ones included.

Labels: ``sam3`` = the SAM3 cache (``sam3_cache.py``); ``b0`` = B0's own 5-class Gaussian labels rendered into the
same cameras (argmax of the rendered one-hot class, alpha > 0.5, else no label), for the Step 3(d) round trip.
Ego pixels (native ``_ego_mask`` rule) are excluded.

Output ``outputs/gfm/b3/<scene>/b3.npz``: hist_{own,all}_{static,dynamic} (N, 32) in the merged order, class-list
version, cache hash, frames, tau_w; ``lift.json`` with run statistics.

    python tools/gfm/lift_scene.py --scenes tools/gfm/scenes/eval10.txt --modes own,all
"""

from __future__ import annotations

import sys

from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script from the repo root

from tools.gfm import gsplat_env  # noqa: F401  (gsplat JIT settings: must run before gsplat is imported)


# isort: split

import argparse
import json
import time

import cv2
import numpy as np
import torch
import yaml

from instant_nurec.primitives.kelvin_primitive import KelvinDynamicLayer
from tools.gfm import cameras as C
from tools.gfm.common import CLASS_LIST, REPO, SAM3_CACHE, chunk_plys, read_scenes
from tools.gfm.hist import readouts
from tools.gfm.lift import (
    NO_LABEL,
    TAU_W,
    GaussianSet,
    LiftImage,
    Rasterizer,
    dynamic_at,
    lift_histograms,
    load_dynamic,
    load_ply,
)


B0_CLASSES = 5  # OTHERS, EGO, SKY, ROAD, MOVABLE
MOVABLE = 4
UNKNOWN = 254  # label of a Gaussian with weight < tau_w


def argmax_labels(H, n_classes: int) -> np.ndarray:
    """argmax of p per Gaussian (uint8), UNKNOWN where the labelled weight is below tau_w."""
    r = readouts(H, n_classes)
    lab = r["p"].argmax(1).astype(np.uint8)
    lab[r["unknown"]] = UNKNOWN
    return lab


def label_shares(lab: np.ndarray, names: list[str]) -> dict:
    known = lab[lab != UNKNOWN]
    counts = np.bincount(known, minlength=len(names))
    return {"n": len(lab), "unknown_share": float(np.mean(lab == UNKNOWN)) if len(lab) else 0.0,
            "class_share_of_known": {n: float(c / max(len(known), 1)) for n, c in zip(names, counts)}}


def class_list() -> tuple[str, list[str]]:
    d = yaml.safe_load(CLASS_LIST.read_text())
    return str(d["version"]), [c["name"] for c in d["classes"]]


def window_frames(merged: dict, wi: int) -> list[tuple[str, int]]:
    return [(str(c), int(t)) for c, t in zip(merged[f"w{wi}_camera"], merged[f"w{wi}_timestamps_us"])]


def merged_dynamic(merged: dict, device: torch.device, wi: int) -> KelvinDynamicLayer | None:
    if "dyn_window_id" not in merged:
        return None
    m = merged["dyn_window_id"] == wi
    if not m.any():
        return None
    t = lambda k: torch.as_tensor(merged[k][m], device=device)
    return KelvinDynamicLayer(rotations=t("dyn_rotations").float(), scales=t("dyn_scales").float(),
                              rgb=t("dyn_rgb").float(), max_densities=t("dyn_max_densities").float(),
                              keyframe_positions=t("dyn_keyframe_positions").float(),
                              keyframe_timestamps_us=t("dyn_keyframe_timestamps_us").long(),
                              falloff=bool(merged["dyn_falloff"]))


def merged_static(merged: dict, device: torch.device) -> GaussianSet:
    t = lambda k: torch.as_tensor(merged[k], device=device).float()
    return GaussianSet(positions=t("static_positions"), quats=t("static_quats"), scales=t("static_scales"),
                       opacities=t("static_opacities"))


class Labels:
    """Label images on the native grid: the SAM3 cache, or B0's own classes rendered (round trip)."""

    def __init__(self, kind: str, scene: str, cache: Path, device: torch.device):
        self.kind, self.scene, self.cache, self.device = kind, scene, cache, device
        self.rasterizer = None

    def sam3(self, cam: str, t_us: int) -> np.ndarray:
        path = self.cache / self.scene / cam / str(t_us) / "sem.png"
        sem = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if sem is None:
            raise FileNotFoundError(f"no SAM3 label {path}")
        return sem

    def b0(self, g: GaussianSet, semantic: torch.Tensor, camera) -> np.ndarray:
        """argmax of B0's rendered one-hot classes (alpha > 0.5) on the camera grid, else NO_LABEL."""
        self.rasterizer = self.rasterizer or Rasterizer()
        colors = torch.nn.functional.one_hot(semantic.long(), 32).float()
        with torch.no_grad():
            out, alpha = self.rasterizer(g, colors, camera)
        lab = out[..., :B0_CLASSES].argmax(-1)
        lab[alpha[..., 0] <= 0.5] = NO_LABEL
        return lab.to(torch.uint8).cpu().numpy()


def images_for(frames, index, labels: Labels, ego: dict, render_set=None) -> list[LiftImage]:
    out = []
    for cam, t in frames:
        camera = C.native_camera(index, cam, t)
        if labels.kind == "sam3":
            lab = labels.sam3(cam, t)
        else:
            g, sem, dyn = render_set
            gg = g
            if dyn is not None:
                d = dynamic_at(dyn, t)
                gg = GaussianSet(*(torch.cat([a, b]) for a, b in zip(
                    (g.positions, g.quats, g.scales, g.opacities), (d.positions, d.quats, d.scales, d.opacities))))
                sem = torch.cat([sem, torch.full((len(dyn),), MOVABLE, device=sem.device, dtype=sem.dtype)])
            lab = labels.b0(gg, sem, camera)
        out.append(LiftImage(camera=camera, labels=lab, ego=ego[cam], area_scale=1.0))
    return out


def lift_scene(scene: str, modes: list[str], label_kind: str, export_dir: Path, merged_dir: Path, out_dir: Path,
               cache: Path, device: torch.device, max_windows: int | None = None) -> dict:
    version, names = class_list()
    n_classes = B0_CLASSES if label_kind == "b0" else len(names)
    merged = dict(np.load(merged_dir / scene / "merged.npz"))
    index = C.load_index(scene)
    cams = sorted({str(c) for c in merged["w0_camera"]})
    ego = {c: C.native_ego_mask(index, c) for c in cams}
    labels = Labels(label_kind, scene, cache, device)
    rasterizer = Rasterizer()
    n_w = int(merged["n_windows"]) if max_windows is None else min(max_windows, int(merged["n_windows"]))
    wid, src = merged["static_window_id"], merged["static_src_index"]
    n_static = len(wid)
    n_dyn = len(merged["dyn_window_id"]) if "dyn_window_id" in merged else 0
    res, stats = {}, {"scene": scene, "labels": label_kind, "n_classes": n_classes, "resolution": "native",
                      "n_static": n_static, "n_dynamic": n_dyn, "windows": {}}
    frames_all = [(scene, c, t) for wi in range(n_w) for c, t in window_frames(merged, wi)]

    if "own" in modes:
        Hs = np.zeros((n_static, 32), np.float32)
        Hd = np.zeros((n_dyn, 32), np.float32)
        plys = chunk_plys(export_dir, scene)
        for wi in range(n_w):
            static = load_ply(plys[wi], device)
            dynamic = load_dynamic(plys[wi].with_suffix(".dynamic.npz"), device)
            render_set = (static, static.semantic, dynamic) if label_kind == "b0" else None
            t0 = time.time()
            imgs = images_for(window_frames(merged, wi), index, labels, ego, render_set)
            t_labels = time.time() - t0
            h_s, h_d, st = lift_histograms(static, dynamic, imgs, n_classes, rasterizer)
            # full-window labels (E-con renders the whole window, pruned Gaussians included)
            res[f"own_w{wi}_label"] = argmax_labels(h_s, n_classes)
            if h_d is not None:
                res[f"own_w{wi}_dyn_label"] = argmax_labels(h_d, n_classes)
            if label_kind == "b0":
                lab, b0 = res[f"own_w{wi}_label"], static.semantic.cpu().numpy()
                known = lab != UNKNOWN
                st["roundtrip_agreement_known"] = float(np.mean(lab[known] == b0[known]))
                st["roundtrip_known_share"] = float(known.mean())
            rows = np.nonzero(wid == wi)[0]
            Hs[rows] = h_s[torch.as_tensor(src[rows], device=device)].cpu().numpy()
            if h_d is not None:
                Hd[np.nonzero(merged["dyn_window_id"] == wi)[0]] = h_d.cpu().numpy()
            stats["windows"][f"own_{wi}"] = {**st, "n_static_window": len(static), "label_s": t_labels}
            print(f"{scene} own w{wi}: {len(static):,} static, {0 if dynamic is None else len(dynamic):,} dynamic, "
                  f"{st['s_per_image']:.2f} s/image, peak {st['peak_memory_gb']:.1f} GB", flush=True)
            del static, dynamic, h_s, h_d
            torch.cuda.empty_cache()
        res["hist_own_static"], res["hist_own_dynamic"] = Hs, Hd

    if "all" in modes:
        static = merged_static(merged, device)
        render_set_static = (static, torch.as_tensor(merged["static_semantic"], device=device).long())
        Hs = torch.zeros(n_static, 32)  # on the CPU: the GPU holds one window's H at a time
        Hd = np.zeros((n_dyn, 32), np.float32)
        seen = set()
        for wi in range(n_w):
            dynamic = merged_dynamic(merged, device, wi)
            render_set = (*render_set_static, dynamic) if label_kind == "b0" else None
            frames = window_frames(merged, wi)
            new, repeat = [f for f in frames if f not in seen], [f for f in frames if f in seen]
            seen.update(frames)
            h_d = None
            for part, tag in ((new, f"all_{wi}"), (repeat, f"all_{wi}_repeat")):
                if not part:
                    continue
                imgs = images_for(part, index, labels, ego, render_set)
                h_s, h_dp, st = lift_histograms(static, dynamic, imgs, n_classes, rasterizer, hist_device="cpu")
                if tag == f"all_{wi}":  # a repeated image adds to window wi's dynamic Gaussians only
                    Hs += h_s
                del h_s
                h_d = h_dp if h_d is None else h_d + h_dp
                stats["windows"][tag] = st
                print(f"{scene} {tag.replace('all_', 'all w')}: {len(part)} images, {st['s_per_image']:.2f} s/image, "
                      f"peak {st['peak_memory_gb']:.1f} GB", flush=True)
            if h_d is not None:
                Hd[np.nonzero(merged["dyn_window_id"] == wi)[0]] = h_d.cpu().numpy()
        res["hist_all_static"], res["hist_all_dynamic"] = Hs.numpy(), Hd

    shown = names if label_kind == "sam3" else ["OTHERS", "EGO", "SKY", "ROAD", "MOVABLE"]
    for mode in ("own", "all"):
        if f"hist_{mode}_static" in res:
            stats[f"{mode}_static"] = label_shares(argmax_labels(res[f"hist_{mode}_static"], n_classes), shown)
            stats[f"{mode}_dynamic"] = label_shares(argmax_labels(res[f"hist_{mode}_dynamic"], n_classes), shown)
    if label_kind == "b0" and "hist_own_static" in res:
        lab = argmax_labels(res["hist_own_static"], n_classes)
        known = lab != UNKNOWN
        stats["roundtrip_merged_static"] = {
            "agreement_known": float(np.mean(lab[known] == merged["static_semantic"][known])),
            "known_share": float(known.mean())}
    meta = {}
    if label_kind == "sam3":
        meta = json.loads((cache / "meta.json").read_text())
    out = out_dir / scene
    out.mkdir(parents=True, exist_ok=True)
    name = "b3.npz" if label_kind == "sam3" else "roundtrip_b0.npz"
    if (out / name).exists():  # keep the other pass's arrays (own and all run separately for memory)
        old = dict(np.load(out / name))
        if str(old["cache_hash"]) != meta.get("cache_hash", "") or float(old["tau_w"]) != TAU_W:
            raise ValueError(f"{out / name}: different cache hash or tau_w; move it away first")
        res = {**{k: v for k, v in old.items() if k.startswith(("hist_", "own_w"))}, **res}
        old_stats = json.loads((out / name.replace(".npz", ".json")).read_text())
        stats = {**old_stats, **stats, "windows": {**old_stats.get("windows", {}), **stats["windows"]}}
    tmp = out / f"{name}.tmp"  # written whole, then renamed: readers never see a partial file
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **res, class_list_version=version, class_names=np.array(names),
                            n_classes=n_classes, cache_hash=meta.get("cache_hash", ""), tau_w=TAU_W,
                            frames=np.array(frames_all, dtype=object).astype(str), resolution="native",
                            labels=label_kind)
    tmp.replace(out / name)
    (out / name.replace(".npz", ".json")).write_text(json.dumps(stats, indent=1))
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", required=True)
    parser.add_argument("--modes", default="own,all")
    parser.add_argument("--labels", choices=("sam3", "b0"), default="sam3")
    parser.add_argument("--export-dir", type=Path, default=REPO / "outputs/gfm/b0_export")
    parser.add_argument("--merged-dir", type=Path, default=REPO / "outputs/gfm/merged")
    parser.add_argument("--out-dir", type=Path, default=REPO / "outputs/gfm/b3")
    parser.add_argument("--cache", type=Path, default=SAM3_CACHE)
    parser.add_argument("--max-windows", type=int, default=None, help="measurement runs only")
    args = parser.parse_args()
    device = torch.device("cuda")
    for scene in read_scenes(args.scenes):
        lift_scene(scene, args.modes.split(","), args.labels, args.export_dir, args.merged_dir, args.out_dir,
                   args.cache, device, args.max_windows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
