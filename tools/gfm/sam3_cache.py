"""SAM3 label cache (Gaussian FM plan, G-03 / G-05b step 0b): one semantic map per keyframe image.

Run in the `sam3` conda env (/home1/irteam/miniconda3/envs/sam3/bin/python). SAM3 image mode, the text prompts of
the class list (``prompt``: one per class in v0; ``prompts``: one or more per class in v1), SAM3's default score
threshold (Sam3Processor confidence_threshold = 0.5, untuned). The image is encoded once and the text features of every
prompt are cached, so a prompt costs one grounding pass.

Per image, at native resolution (nuScenes 1600x900), a pixel takes the class of the highest-scoring instance mask that
covers it, whichever of the class's prompts found it (class order, then prompt order, breaks exact score ties):

    <root>/<scene>/<CAM>/<t_us>/sem.png    uint8, class index = channel of the class list, 255 = no mask
    <root>/<scene>/<CAM>/<t_us>/score.png  uint8, round(score * 255) of the winning instance, 0 where sem = 255
    <root>/meta.json                       teacher identity + provenance + cache_hash (see below)
    <root>/pixel_share.csv, .json          written by --check

Images = every keyframe of every camera of the scene: the entries of data/index/geo/nusc/{train,val}/<scene>.pkl
`frames[CAM]` whose `img` path contains '/samples/'. t_us is the entry's t_us.

meta.json fields: weights {path, resolved_path, sha256, size}, prompts (class -> list), score_threshold, class_list_version,
class_list_sha256, code_sha256 (of this file), image_mode, licence {path, first_lines}, git {sha, dirty},
cache_hash. cache_hash = sha256 over the canonical JSON of the identity fields (weights sha256, prompts,
score_threshold, class_list_version, class_list_sha256, code_sha256, resolution rule); git and licence are provenance
and are not hashed, so the hash survives unrelated commits. A rerun with a different identity refuses to write into
an existing cache root.

Usage (default class list v2 into /home1/irteam/data/gfm/sam3_cache_v2; earlier caches: v0 in
/home1/irteam/data/gfm/sam3_cache, v1 in .../sam3_cache_v1, each built with --class-list and --out):
    sam3_cache.py --scenes tools/gfm/scenes/dev.txt tools/gfm/scenes/eval10.txt --out <root>      # build, resumable
    sam3_cache.py --estimate N --out <root>                                                        # s/image + eval-99 estimate
    sam3_cache.py --check --scenes ... --out <root>                                                # completeness + pixel shares
"""

import argparse
import csv
import hashlib
import json
import pickle
import subprocess
import sys
import time

from pathlib import Path

import numpy as np
import yaml


REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CLASS_LIST = HERE / "classes" / "class_list_v2.yaml"
INDEX = REPO / "data" / "index" / "geo" / "nusc"
SAM3_REPO = Path("/home1/irteam/workspace/sam3")
WEIGHTS = Path(
    "/home1/irteam/.cache/huggingface/hub/models--facebook--sam3/snapshots/3c879f39826c281e95690f02c7821c4de09afae7/sam3.pt"
)
LICENCE = SAM3_REPO / "LICENSE"
DEFAULT_ROOT = Path("/home1/irteam/data/gfm/sam3_cache_v2")
SCORE_THRESHOLD = 0.5  # Sam3Processor default confidence_threshold, untuned
NO_MASK = 255


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def load_class_list(path: Path = CLASS_LIST) -> tuple[str, list[str], list[list[str]]]:
    """(version, class names, prompts of each class)."""
    cl = yaml.safe_load(path.read_text())
    prompts = [list(c["prompts"]) if "prompts" in c else [c["prompt"]] for c in cl["classes"]]
    return cl["version"], [c["name"] for c in cl["classes"]], prompts


def flat_prompts(prompts: list[list[str]]) -> tuple[list[str], list[int]]:
    """Every prompt once, in class order, and the class index of each."""
    return [p for ps in prompts for p in ps], [c for c, ps in enumerate(prompts) for _ in ps]


def read_scene_names(files: list[str]) -> list[str]:
    names = []
    for f in files:
        names += [ln.strip() for ln in Path(f).read_text().splitlines() if ln.strip()]
    return sorted(dict.fromkeys(names))


def load_index(scene: str) -> dict:
    for split in ("val", "train"):
        p = INDEX / split / f"{scene}.pkl"
        if p.exists():
            with open(p, "rb") as f:
                return pickle.load(f)
    raise FileNotFoundError(f"no geo index pickle for {scene}")


def keyframes(scene: str) -> list[tuple[str, int, str]]:
    """(camera, t_us, image path) of every keyframe image of the scene, cameras in index order."""
    out = []
    for cam, frames in load_index(scene)["frames"].items():
        out += [(cam, int(f["t_us"]), f["img"]) for f in frames if "/samples/" in f["img"]]
    return out


def entry_dir(root: Path, scene: str, cam: str, t_us: int) -> Path:
    return root / scene / cam / str(t_us)


def git_info() -> dict:
    def run(*a):
        return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True, check=False).stdout.strip()

    return {"sha": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain")), "repo": str(REPO)}


def build_meta(class_list: Path) -> dict:
    version, names, prompts = load_class_list(class_list)
    st = WEIGHTS.stat()
    meta = {
        "weights": {
            "path": str(WEIGHTS),
            "resolved_path": str(WEIGHTS.resolve()),
            "size": st.st_size,
            "sha256": None,  # filled by caller (slow)
        },
        "prompts": dict(zip(names, prompts)),
        "score_threshold": SCORE_THRESHOLD,
        "class_list_version": version,
        "class_list_sha256": hashlib.sha256(class_list.read_bytes()).hexdigest(),
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "image_mode": "SAM3 image model + Sam3Processor, bf16 autocast, text prompts of each class, masks = sigmoid > 0.5 "
        "bilinearly upsampled to native resolution, per-pixel conflict = highest instance score over all prompts "
        "(pixel takes that prompt's class), prompts batched 14 per pass",
        "resolution": "native image resolution (no resize)",
        "licence": {
            "path": str(LICENCE),
            "first_lines": LICENCE.read_text().splitlines()[:3],
            "note": "licence file shipped with the SAM3 code in the repo the weights are loaded with; the weights "
            "snapshot itself (HF facebook/sam3) carries no licence file on disk. Terms: read the file, not this note.",
        },
        "git": git_info(),
    }
    return meta


def cache_hash(meta: dict) -> str:
    ident = {
        "weights_sha256": meta["weights"]["sha256"],
        "prompts": meta["prompts"],
        "score_threshold": meta["score_threshold"],
        "class_list_version": meta["class_list_version"],
        "class_list_sha256": meta["class_list_sha256"],
        "code_sha256": meta["code_sha256"],
        "resolution": meta["resolution"],
    }
    return hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()


def write_meta(root: Path, class_list: Path) -> dict:
    """Create root/meta.json, or verify an existing one has the same identity (refuse otherwise)."""
    root.mkdir(parents=True, exist_ok=True)
    mpath = root / "meta.json"
    meta = build_meta(class_list)
    old = json.loads(mpath.read_text()) if mpath.exists() else None
    if old is not None and old["weights"]["size"] == meta["weights"]["size"]:
        meta["weights"]["sha256"] = old["weights"]["sha256"]  # same file size: reuse, skip the 3.4 GB hash
    else:
        print("hashing weights ...", flush=True)
        meta["weights"]["sha256"] = sha256_file(WEIGHTS)
    meta["cache_hash"] = cache_hash(meta)
    if old is not None and old.get("cache_hash") != meta["cache_hash"]:
        raise SystemExit(f"{mpath} has cache_hash {old.get('cache_hash')}, this run has {meta['cache_hash']}: refusing")
    mpath.write_text(json.dumps(meta, indent=2) + "\n")
    return meta


class Teacher:
    """SAM3 image model with cached text features; `label(pil)` -> (sem uint8 HxW, score uint8 HxW).

    Prompts are run `prompt_batch` at a time through one grounding pass (the image is encoded once per image).
    On CUDA OOM the batch is halved. Batch size changes bf16 numerics marginally (a +-1 instance on a few images).
    """

    def __init__(self, prompts: list[str], cls_of: list[int], device: str = "cuda", prompt_batch: int = 14):
        import torch

        sys.path.insert(0, str(SAM3_REPO))
        from sam3.model.data_misc import FindStage
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self.torch, self.FindStage = torch, FindStage
        self.device = device
        self.batch = prompt_batch
        model = build_sam3_image_model(device=device, checkpoint_path=str(WEIGHTS), load_from_HF=False)
        self.model = model
        self.proc = Sam3Processor(model, device=device, confidence_threshold=SCORE_THRESHOLD)
        with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
            text = [model.backbone.forward_text([p], device=device) for p in prompts]
        self.n = len(prompts)
        self.cls_of = cls_of
        self.lang_feats = torch.cat([t["language_features"] for t in text], 1)  # (seq, n, d)
        self.lang_mask = torch.cat([t["language_mask"] for t in text], 0)  # (n, seq)

    def _ground(self, state: dict, idx: list[int]):
        """One grounding pass for prompts idx: -> (prompt index, score, upsampled bool mask) of kept instances."""
        torch = self.torch
        q = len(idx)
        sel = torch.tensor(idx, device=self.device)
        bo = state["backbone_out"]
        bo["language_features"] = self.lang_feats[:, sel]
        bo["language_mask"] = self.lang_mask[sel]
        find = self.FindStage(
            img_ids=torch.zeros(q, dtype=torch.long, device=self.device),
            text_ids=torch.arange(q, device=self.device),
            input_boxes=None,
            input_boxes_mask=None,
            input_boxes_label=None,
            input_points=None,
            input_points_mask=None,
        )
        out = self.model.forward_grounding(
            backbone_out=bo, find_input=find, geometric_prompt=self.model._get_dummy_prompt(q), find_target=None
        )
        probs = (out["pred_logits"].sigmoid() * out["presence_logit_dec"].sigmoid().unsqueeze(1)).squeeze(-1)  # (q, nq)
        keep = probs > SCORE_THRESHOLD
        qi, _ = keep.nonzero(as_tuple=True)
        scores = probs[keep].float()
        logits = out["pred_masks"][keep]  # (k, h', w')
        h, w = state["original_height"], state["original_width"]
        res = []
        for j in range(len(scores)):
            m = torch.nn.functional.interpolate(
                logits[j][None, None].float(), (h, w), mode="bilinear", align_corners=False
            )
            res.append((idx[int(qi[j])], scores[j], m[0, 0].sigmoid() > 0.5))
        return res

    def label(self, pil) -> tuple[np.ndarray, np.ndarray]:
        torch = self.torch
        w, h = pil.size
        best = torch.zeros((h, w), device=self.device)
        sem = torch.full((h, w), NO_MASK, dtype=torch.uint8, device=self.device)
        found = []
        with torch.inference_mode(), torch.autocast(self.device, dtype=torch.bfloat16):
            state = self.proc.set_image(pil)
            s = 0
            while s < self.n:
                idx = list(range(s, min(self.n, s + self.batch)))
                try:
                    found += self._ground(state, idx)
                except torch.OutOfMemoryError:
                    if self.batch == 1:
                        raise
                    self.batch //= 2
                    torch.cuda.empty_cache()
                    print(f"CUDA OOM: prompt batch -> {self.batch}", flush=True)
                    continue
                s += len(idx)
            # per pixel: highest score wins, lower class index (then prompt index) wins an exact tie
            for p, score, mask in sorted(found, key=lambda t: t[0]):
                win = mask & (score > best)
                best = torch.where(win, score, best)
                sem = torch.where(win, torch.tensor(self.cls_of[p], dtype=torch.uint8, device=self.device), sem)
        score_u8 = (best * 255).round().clamp(0, 255).to(torch.uint8)
        return sem.cpu().numpy(), score_u8.cpu().numpy()


def write_png(path: Path, arr: np.ndarray) -> None:
    import cv2

    tmp = path.with_name(path.name + ".tmp.png")
    assert cv2.imwrite(str(tmp), arr)
    tmp.rename(path)


def build(root: Path, scenes: list[str], device: str, class_list: Path, max_images: int | None = None) -> None:
    from PIL import Image

    meta = write_meta(root, class_list)
    print(f"cache_hash {meta['cache_hash']}", flush=True)
    teacher = Teacher(*flat_prompts(load_class_list(class_list)[2]), device)
    todo = [(s, *k) for s in scenes for k in keyframes(s)]
    todo = [
        t for t in todo if not all((entry_dir(root, *t[:1], t[1], t[2]) / n).exists() for n in ("sem.png", "score.png"))
    ]
    if max_images is not None:
        todo = todo[:max_images]
    print(f"{len(todo)} images to label ({len(scenes)} scenes)", flush=True)
    t0 = time.time()
    for i, (scene, cam, t_us, img) in enumerate(todo):
        d = entry_dir(root, scene, cam, t_us)
        d.mkdir(parents=True, exist_ok=True)
        sem, score = teacher.label(Image.open(img).convert("RGB"))
        write_png(d / "score.png", score)
        write_png(d / "sem.png", sem)  # sem.png last: its presence marks a complete entry
        if i % 20 == 0 or i == len(todo) - 1:
            el = time.time() - t0
            print(f"[{i + 1}/{len(todo)}] {scene} {cam} {t_us} {el / (i + 1):.2f} s/img elapsed {el:.0f}s", flush=True)


def estimate(root: Path, n: int, device: str, class_list: Path) -> None:
    """Time n images of one eval scene (after one warm-up image), write the eval-99 estimate."""
    from PIL import Image

    prompts, cls_of = flat_prompts(load_class_list(class_list)[2])
    t_load = time.time()
    teacher = Teacher(prompts, cls_of, device)
    t_load = time.time() - t_load
    scene = read_scene_names([str(HERE / "scenes" / "eval10.txt")])[0]
    kf = keyframes(scene)
    step = max(1, len(kf) // (n + 1))
    sample = kf[::step][: n + 1]
    teacher.label(Image.open(sample[0][2]).convert("RGB"))  # warm-up
    import torch

    torch.cuda.synchronize()
    t0 = time.time()
    for cam, t_us, img in sample[1:]:
        teacher.label(Image.open(img).convert("RGB"))
    torch.cuda.synchronize()
    per = (time.time() - t0) / max(1, len(sample) - 1)
    peak = torch.cuda.max_memory_allocated() / 2**30
    val = read_scene_names([str(HERE / "scenes" / "eval99.txt")])
    n99 = sum(len(keyframes(s)) for s in val)
    dev_eval10 = read_scene_names([str(HERE / "scenes" / "dev.txt"), str(HERE / "scenes" / "eval10.txt")])
    n12 = sum(len(keyframes(s)) for s in dev_eval10)
    lines = [
        f"SAM3 label cache time estimate, measured {time.strftime('%Y-%m-%d %H:%M')} on {torch.cuda.get_device_name(0)}",
        f"scene {scene}, {len(sample) - 1} images after 1 warm-up image, {len(prompts)} prompts, native 1600x900 masks",
        f"model load {t_load:.1f} s, {per:.2f} s/image, peak CUDA memory allocated {peak:.1f} GiB",
        f"dev + eval10: {len(dev_eval10)} scenes, {n12} keyframe images -> {n12 * per / 3600:.2f} GPU-hours",
        f"eval99: {len(val)} scenes, {n99} keyframe images (6 cameras) -> {n99 * per / 3600:.2f} GPU-hours",
        "GPU is shared with other jobs; wall time scales with contention.",
    ]
    root.mkdir(parents=True, exist_ok=True)
    (root / "estimate.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def check(root: Path, scenes: list[str], class_list: Path) -> int:
    import cv2

    meta = json.loads((root / "meta.json").read_text()) if (root / "meta.json").exists() else None
    if meta is None:
        print("FAIL: no meta.json")
        return 1
    names = load_class_list(class_list)[1]
    missing, total, n_cls = [], 0, len(names)
    counts = {s: np.zeros(n_cls + 1, np.int64) for s in scenes}  # last bin = no mask (255)
    present = {s: np.zeros(n_cls, np.int64) for s in scenes}  # images in which the class appears
    n_img = dict.fromkeys(scenes, 0)
    for s in scenes:
        for cam, t_us, _ in keyframes(s):
            total += 1
            d = entry_dir(root, s, cam, t_us)
            if not ((d / "sem.png").exists() and (d / "score.png").exists()):
                missing.append(f"{s}/{cam}/{t_us}")
                continue
            sem = cv2.imread(str(d / "sem.png"), cv2.IMREAD_UNCHANGED)
            if sem is None or sem.ndim != 2 or sem.dtype != np.uint8:
                missing.append(f"{s}/{cam}/{t_us} (unreadable sem.png)")
                continue
            bc = np.bincount(sem.ravel(), minlength=256)
            counts[s] += np.append(bc[:n_cls], bc[NO_MASK])
            present[s] += bc[:n_cls] > 0
            n_img[s] += 1
    tot = sum(counts.values())
    rows = names + ["no_mask"]
    with open(root / "pixel_share.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "share_all", "images_with_class_frac", *scenes])
        n_all = max(1, sum(n_img.values()))
        pres_all = sum(present.values())
        for i, r in enumerate(rows):
            frac = pres_all[i] / n_all if i < n_cls else ""
            w.writerow(
                [
                    r,
                    f"{tot[i] / max(1, tot.sum()):.6f}",
                    frac if frac == "" else f"{frac:.4f}",
                    *[f"{counts[s][i] / max(1, counts[s].sum()):.6f}" for s in scenes],
                ]
            )
    (root / "pixel_share.json").write_text(
        json.dumps(
            {
                "cache_hash": meta["cache_hash"],
                "n_images": n_all,
                "share": {r: float(tot[i] / max(1, tot.sum())) for i, r in enumerate(rows)},
                "images_with_class_frac": {names[i]: float(pres_all[i] / n_all) for i in range(n_cls)},
            },
            indent=2,
        )
        + "\n"
    )
    print(f"{total - len(missing)}/{total} entries present for {len(scenes)} scenes; cache_hash {meta['cache_hash']}")
    for m in missing[:20]:
        print("MISSING", m)
    print(f"pixel shares -> {root / 'pixel_share.csv'}")
    return 1 if missing else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_ROOT)
    ap.add_argument(
        "--scenes", nargs="+", default=[str(HERE / "scenes" / "dev.txt"), str(HERE / "scenes" / "eval10.txt")]
    )
    ap.add_argument("--class-list", type=Path, default=CLASS_LIST)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-images", type=int)
    ap.add_argument("--estimate", type=int, metavar="N", help="time N images, write <out>/estimate.txt")
    ap.add_argument("--check", action="store_true", help="completeness check + pixel-share table; exit 1 if incomplete")
    a = ap.parse_args()
    if a.estimate:
        estimate(a.out, a.estimate, a.device, a.class_list)
    elif a.check:
        sys.exit(check(a.out, read_scene_names(a.scenes), a.class_list))
    else:
        build(a.out, read_scene_names(a.scenes), a.device, a.class_list, a.max_images)


if __name__ == "__main__":
    main()
