"""E2: single-chunk render quality outside its own context window (step 0 of the cross-window plan).

argv: OUT LOG CKPT|released
LOG is a 2 Hz OpenScene index pickle (every keyframe has MoGe-3 depth and an M2F mask).
Chunks: the shipped predict chunking (--n-frames 8, 750 ms max gap, --max-chunks 32: whole log).
For chunk i and camera s, targets are keyframes of s that are not chunk i's context frames (>= 50 ms away), binned by
time to chunk i's context span [lo_i, hi_i] (all cameras): inside, then 0-0.5 / 0.5-1 / 1-2 / 2-3 / 3-5 s before
(behind) or after (ahead). One target per (chunk, camera, bin, side), the middle candidate.
Render: chunk i's static layer + its observed sky (no dynamic layer), moved into chunk 0's frame.
Mask (labels only, so the same for every checkpoint):
  covered: the target pixel's MoGe point (target ray x label distance) is seen by some context frame of chunk i,
           i.e. it projects inside that frame and |its distance - that frame's label distance| <= 5% + 0.5 m;
  static:  not MOVABLE / EGO (dilated 2 px), not SKY, mask present.
Metrics on the mask: PSNR of chunk i, PSNR of the view's nearest chunk (its same-camera context frame nearest in
time) on the same pixels, and the rendered depth error |d_render / d_label - 1| (median) of chunk i.
"""
import json
import os.path as osp
import sys

import numpy as np
import torch

import instant_nurec.predict.render_preview as rp
import instant_nurec.predict.run as prun
from instant_nurec import cli
from instant_nurec.datasets.instantnurec_base import CameraSubsampler
from instant_nurec.predict.primitive_merge import build_world_camera_frustums
from instant_nurec.primitives.kelvin_primitive import KelvinInstantNuRecPrimitive
from instant_nurec.primitives.kelvin_primitive import KelvinSemanticClass as C
from instant_nurec.utils.batch import InstantNuRecDataBatch
from instant_nurec.utils.geometry import se3_matrix_inverse, tquat_to_se3_matrix
from instant_nurec.utils.misc import unpack_optional

OUT, LOG, CKPT = sys.argv[1], sys.argv[2], sys.argv[3]
BINS = [(0, 500_000), (500_000, 1_000_000), (1_000_000, 2_000_000), (2_000_000, 3_000_000), (3_000_000, 5_000_000)]

captured = {}
prun.run_predict = lambda config: captured.setdefault("config", config)
cli.main(["--model", "pa-multiview", "--index-path", LOG, "--output-dir", OUT, "--include-dynamic",
          "--motion-source", "learned", "--merge", "--n-frames", "8", "--max-chunks", "32"]
         + ([] if CKPT == "released" else ["--checkpoint", CKPT]))
config = captured["config"]

import instant_nurec.datasets  # noqa: F401,E402
import instant_nurec.model as systems  # noqa: E402

prun._seed_everything(config.seed)
system = systems.make(config).to("cuda").eval()

_real = rp.require_gsplat()
LAST = {}


def _with_distance(**kw):  # 4th colour channel = distance to the camera centre -> expected ray distance
    c = torch.linalg.inv(kw["viewmats"][0])[:3, 3]
    kw["colors"] = torch.cat([kw["colors"], torch.linalg.norm(kw["means"] - c, dim=-1, keepdim=True)], dim=-1)
    rgb, alpha, meta = _real(**kw)
    LAST["dist"] = rgb[0, ..., 3] / alpha[0, ..., 0].clamp_min(1e-6)
    return rgb[..., :3], alpha, meta


rp.require_gsplat = lambda: _with_distance


def static_only(p):
    return KelvinInstantNuRecPrimitive(static_layer=p.static_layer, dynamic_layers=[], sky_cubemap=p.sky_cubemap,
                                       sky_cubemap_mask=p.sky_cubemap_mask, affine_matrix=p.affine_matrix)


def to_batch(ctx, rig):
    b = InstantNuRecDataBatch(context=[ctx], context_rig=[rig], cuboid_tracks=None, meta=None).to("cuda")
    b.maybe_compute_rendering_data(device=system.device)
    return b


def times(ctx):
    return [int(t[1]) for t in ctx.rendering.camera.timestamps_startend_us_cpu]


with torch.inference_mode():
    batch = next(iter(system.datamodule.predict_dataloader())).to("cuda")
    batch.maybe_compute_rendering_data(device=system.device)
    n = len(batch)
    ds = system.datamodule.predict_dataset
    idx = ds.indexes[0]
    cams = ds.config.camera_ids
    prims = []
    for i in range(n):
        chunk = batch[i : i + 1]
        p = system.forward(chunk)[0]
        prims.append(static_only(p.preprocess_for_export(chunk.context[0], system.export_preprocess,
                                                         context_rig=chunk.context_rig[0])))
    torch.cuda.empty_cache()
    rigs = unpack_optional(batch.context_rig)
    T_ref = se3_matrix_inverse(rigs[0].T_world_base)
    Tr = [(T_ref @ r.T_world_base).to(device="cuda", dtype=torch.float32) for r in rigs]
    T_world_ref0 = se3_matrix_inverse(rigs[0].T_world_base.double()).cpu().numpy()
    sub = CameraSubsampler(frame_width=ds.config.camera_subsampler.frame_width,
                           frame_height=ds.config.camera_subsampler.frame_height)
    ds.config.depth = True  # labels for the mask only; the model already ran on images
    ds.config.semantic_segmentation = True

    # chunk i's context frames again, with labels, in chunk 0's frame; same frames as the predict batch
    ctx_idx, ctx_lab, frust = [], [], []
    for i in range(n):
        cb = ds._sequential_context(idx, i)
        lab_ctx, lab_rig = ds._build(idx, cb, T_world_ref0, "ctxlab-", sub)
        lb = to_batch(lab_ctx, lab_rig)
        assert times(lb.context[0]) == times(batch.context[i]), f"chunk {i}: label frames differ from predict frames"
        ctx_idx.append(cb)
        ctx_lab.append(unpack_optional(lb.context[0].data.camera.labels.metric_distance)[..., 0])
        frust.append(build_world_camera_frustums(lb, [torch.eye(4, device="cuda")])[0])
        del lb
    torch.cuda.empty_cache()

    # targets
    pairs, frame_batch = [], {cam: set() for cam in cams}
    for i in range(n):
        ctx_t = {cam: np.array([idx["frames"][cam][k]["t_us"] for k in ctx_idx[i][cam]]) for cam in cams}
        lo, hi = min(t.min() for t in ctx_t.values()), max(t.max() for t in ctx_t.values())
        for cam in cams:
            groups = {}
            for k, f in enumerate(idx["frames"][cam]):
                t = int(f["t_us"])
                if np.abs(ctx_t[cam] - t).min() < 50_000 or f["depth"] is None or f["seg"] is None:
                    continue
                if lo <= t <= hi:
                    key = ("inside", 0)
                else:
                    side, dt = ("behind", lo - t) if t < lo else ("ahead", t - hi)
                    b = [j for j, (a, z) in enumerate(BINS) if a <= dt < z]
                    if not b:
                        continue
                    key = (side, b[0])
                groups.setdefault(key, []).append((k, t))
            for (side, b), cand in groups.items():
                k, t = cand[len(cand) // 2]
                pairs.append({"chunk": i, "cam": cam, "k": k, "t": t, "side": side, "bin": b})
                frame_batch[cam].add(k)
    frame_batch = {cam: sorted(v) for cam, v in frame_batch.items()}
    held, held_rig = ds._build(idx, frame_batch, T_world_ref0, "e2-", sub)
    hb = to_batch(held, held_rig)
    hctx = hb.context[0]
    fpos = {}
    f = 0
    for cam in cams:  # _build orders frames camera by camera, as frame_batch
        for k in frame_batch[cam]:
            fpos[(cam, k)] = f
            f += 1
    assert f == hctx.data.camera.b
    ht = times(hctx)
    for (cam, k), g in fpos.items():
        assert abs(ht[g] - int(idx["frames"][cam][k]["t_us"])) < 1000, (cam, k, ht[g], idx["frames"][cam][k]["t_us"])
    labels = hctx.data.camera.labels
    gts = unpack_optional(labels.rgb)
    dgt = unpack_optional(labels.metric_distance)[..., 0]
    sem = unpack_optional(labels.semantic_class)[..., 0]
    mov = (sem == int(C.MOVABLE)) | (sem == int(C.EGO))
    mov = torch.nn.functional.max_pool2d(mov.float()[:, None], 5, stride=1, padding=2)[:, 0] > 0
    static_px = (~mov & (sem != int(C.SKY)) & (sem != 255)).cuda()
    rays = hctx.rendering.camera.rays  # (F, H, W, 6) origin, direction in chunk 0's frame
    centres = [tquat_to_se3_matrix(hctx.rendering.camera.poses_tquat_startend[g, 1], unbatch=True)[:3, 3]
               for g in range(hctx.data.camera.b)]
    dn = torch.linalg.norm(rays[..., 3:], dim=-1)
    print(f"ray direction norm {dn.min().item():.4f}-{dn.max().item():.4f}", flush=True)
    print(f"{n} chunks, {len(pairs)} (chunk, target) pairs over {hctx.data.camera.b} keyframes", flush=True)

    def covered(i, g):
        d = dgt[g].cuda()
        valid = d > 0
        X = (rays[g, ..., :3] + rays[g, ..., 3:] * d[..., None])[valid]
        seen = torch.zeros(len(X), dtype=torch.bool, device="cuda")
        for c, fr in enumerate(frust[i]):
            T = fr.poses_T_startend[1]
            Ti = se3_matrix_inverse(T, unbatch=True)
            cam_pts = X @ Ti[:3, :3].T + Ti[:3, 3]
            front = torch.nonzero(cam_pts[:, 2] > 0, as_tuple=True)[0]
            if len(front) == 0:
                continue
            pr = fr.camera_model.camera_rays_to_pixels(cam_pts[front])
            px = pr.pixels.long()
            dc = ctx_lab[i][c]
            h, w = dc.shape
            ins = pr.valid_flag.to(px.device) & (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
            front, px = front[ins], px[ins]
            lab = dc[px[:, 1], px[:, 0]]
            dist = torch.linalg.norm(X[front] - T[:3, 3], dim=-1)
            ok = (lab > 0) & ((dist - lab).abs() <= 0.05 * lab + 0.5)
            seen[front[ok]] = True
        out = torch.zeros_like(valid)
        out[valid] = seen
        return out

    def covered_self_check():
        lb_ctx, lb_rig = ds._build(idx, {c_: ctx_idx[0][c_][:1] for c_ in cams}, T_world_ref0, "chk-", sub)
        b_ = to_batch(lb_ctx, lb_rig)
        global rays, dgt
        r0, d0 = rays, dgt
        rays = b_.context[0].rendering.camera.rays
        dgt = unpack_optional(b_.context[0].data.camera.labels.metric_distance)[..., 0]
        cov = covered(0, 0)
        frac = (cov.sum() / (dgt[0] > 0).sum().clamp_min(1)).item()
        rays, dgt = r0, d0
        return frac

    print(f"self-check: chunk 0 context frame covered by its own labels: {covered_self_check():.3f}", flush=True)

    def render(prim, g):
        rgb, _, _ = rp.render_composited_frame(prim, hctx, frame_index=g)
        return rgb, LAST["dist"]

    # nearest chunk per target view (same camera, context time nearest)
    def nearest_chunk(cam, t):
        return int(np.argmin([np.abs(np.array([idx["frames"][cam][k]["t_us"] for k in ctx_idx[i][cam]]) - t).min()
                              for i in range(n)]))

    for p_ in pairs:
        p_["g"] = fpos[(p_["cam"], p_["k"])]
        p_["nearest"] = nearest_chunk(p_["cam"], p_["t"])
    near = {}
    for j in range(n):
        pj = prims[j].rigid_transform(Tr[j])
        for g in sorted({p_["g"] for p_ in pairs if p_["nearest"] == j}):
            near[g] = render(pj, g)[0].half().cpu()
        del pj
        torch.cuda.empty_cache()

    rows = []
    for i in range(n):
        pi = prims[i].rigid_transform(Tr[i])
        cc = {cam: torch.stack([tquat_to_se3_matrix(batch.context[i].rendering.camera.poses_tquat_startend[f_, 1],
                                                    unbatch=True)[:3, 3] @ Tr[i][:3, :3].T + Tr[i][:3, 3]
                                for f_, m in enumerate(batch.context[i].data.camera.meta) if cams[m.unique_sensor_idx] == cam])
              for cam in cams}
        for p_ in [q for q in pairs if q["chunk"] == i]:
            g = p_["g"]
            m = covered(i, g) & static_px[g]
            gt = gts[g].cuda().float()
            rgb, dist = render(pi, g)
            row = {k: p_[k] for k in ("chunk", "cam", "t", "side", "bin", "nearest")}
            row["offset_m"] = float(torch.linalg.norm(cc[p_["cam"]] - centres[g], dim=1).min())
            row["static_frac"] = static_px[g].float().mean().item()
            row["kept_frac"] = m.float().mean().item()
            row["psnr_all"] = (-10 * torch.log10(((rgb - gt) ** 2).mean())).item()
            if m.sum() >= 500:
                se = ((rgb - gt) ** 2).mean(-1)[m].mean()
                se_n = ((near[g].cuda().float() - gt) ** 2).mean(-1)[m].mean()
                row["psnr"] = (-10 * torch.log10(se)).item()
                row["psnr_near"] = (-10 * torch.log10(se_n)).item()
                row["depth_rel"] = (dist[m] / dgt[g].cuda()[m] - 1).abs().median().item()
            rows.append(row)
        del pi
        torch.cuda.empty_cache()

name = osp.basename(LOG)[:-4]
json.dump(rows, open(f"{OUT}/e2_{name}.json", "w"), indent=1)
ok = [r for r in rows if "psnr" in r]
print(f"pairs {len(rows)}, scored (>= 500 masked px) {len(ok)}, kept frac median "
      f"{np.median([r['kept_frac'] for r in rows]):.2f}", flush=True)
labels_ = [("inside", 0)] + [(s, b) for s in ("behind", "ahead") for b in range(len(BINS))]
for side, b in labels_:
    rs = [r for r in ok if r["side"] == side and (side == "inside" or r["bin"] == b)]
    if not rs:
        continue
    tag = "inside" if side == "inside" else f"{side} {BINS[b][0] / 1e6:.1f}-{BINS[b][1] / 1e6:.1f} s"
    other = [r for r in rs if r["nearest"] != r["chunk"]]
    gap = f"{np.mean([r['psnr'] - r['psnr_near'] for r in other]):+6.2f} ({len(other)})" if other else ""
    print(f"  {tag:18s} n {len(rs):4d}  psnr {np.mean([r['psnr'] for r in rs]):6.2f}  "
          f"all-px {np.mean([r['psnr_all'] for r in rs]):6.2f}  depth|rel| {np.median([r['depth_rel'] for r in rs]):.3f}  "
          f"kept {np.median([r['kept_frac'] for r in rs]):.2f}  offset {np.median([r['offset_m'] for r in rs]):5.1f} m  "
          f"gap vs nearest {gap}", flush=True)
print("DONE", flush=True)
