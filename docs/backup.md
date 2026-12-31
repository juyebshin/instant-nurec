# Backup: moving this work to another machine

What to copy to continue on another machine, how big it is, and how to restore it. Inventory measured on 2026-12-20.
**On 2026-12-31 the smaller set (OpenScene front cameras) went to Google Drive: see "Copy on Google Drive".** The rest
of this document is the full inventory and procedure. Sizes are file bytes in GB (10⁹ bytes; `du -h` prints GiB, about
7 % smaller numbers).

## Summary

| What | GB | Files | Can it be remade? |
|---|---|---|---|
| Code not pushed on 2026-12-21 | 0.001 | 9 | pushed since (2026-12-30, see "Code") |
| Checkpoints to keep (of 191.9 GB + 35.6 GB in PMT) | 25.8 | 14 | no, except the released weights |
| Checkpoint of the run in progress on 2026-12-20 | ~3.0 | 1 | finished since; see "Checkpoints" |
| Index pickles, `data/index` | 14.1 | 11,220 | yes, CPU only, but needs the raw datasets and labels |
| Depth labels, `data/moge3` | 908.3 | 2.00 M | only with GPU relabeling |
| Semantic masks, `data/m2f` | 176.8 | 5.71 M | only with Mask2Former in PseudoMapTrainer |
| Normal labels | 0 | 0 | none exist: normals are derived from depth at load time (`KelvinInstantNuRec.prepare_context`) |
| Eval results, scripts and logs in `outputs/`, `results/` | 0.4 | 2.5 k | partly; the scripts there are gitignored |
| **Total, everything above** | **~1,128** | | |
| **Total, current OpenScene front-camera work only** | **~265** | | see "Smaller set" |

The raw images are **not** in these totals, and neither training nor `--index-path` inference runs without them. The
indexes read 2,115 GB of images (see "Raw data").

## Copy on Google Drive (2026-12-31)

The smaller set is on Google Drive (rclone remote `gdrive:`, folder `world-x_transfer/`) as two dated bundles. Each
bundle holds one uncompressed tar with paths relative to `world-x/`, its file list, a per-file md5 list, a README and
`MD5SUMS`. `rclone check` found 0 differences after each upload.

| Bundle | GB | Files | Holds |
|---|---|---|---|
| `inurec_2026-12-30` | 20.50 | 7,996 | the 4 checkpoints below; run logs and resolved configs of every run in `checkpoints/training`; the `data/index/geo/openscene*` pickles and symlinks; the text files of `outputs/` and `results/` |
| `inurec_labels_2026-12-30` | 223.59 | 1,098,171 | `data/moge3/{meta,field_depth/openscene}`, `data/moge3/align_depth/openscene/*/CAM_{F0,L0,R0}`, `data/m2f/openscene/*/seg_CAM_{F0,L0,R0}` |

The checkpoints were picked per camera variant on 2026-12-28:
- `checkpoints/pth/instant_nurec_pq_road_1.0.0.pth`, the released pq weights that every pq config initialises from;
- pq-front: `pmt-openscene-full-sweeps-pqfront-lora-r128-outside20s-reproj-field-12ep` step 3000 (finished);
- pq-multiview front3: `pmt-openscene-full-sweeps-pqmv-front3-lora-r128-outside20s-reproj-field-12ep` `last.ckpt`
  (step 1232 of 3000, where its resume config continues), and
  `pmt-openscene-full-sweeps-pqmv-front3-lora-r128-outside-reproj-8ep` step 2000 (finished and evaluated).

Not on Drive:
- the raw images (421 GB for the 3 cameras; see "Raw data");
- the other cameras and rigs;
- the other checkpoints of "Checkpoints";
- the srnv field labels (79 GB; `SRNV=1 scripts/index/export_openscene_field.sh` rebuilds them in about 4 h on 32 CPUs).

The parent `world-x` checkout holds the lists and scripts that built the bundles (`outputs/transfer/make_lists.sh`,
`rclone_backup.sh`). The same Drive folder holds world-x's other sets. To restore, first clone the repo and create both
path prefixes as in "Restore", then:

```bash
cd /home1/irteam/workspace
for b in inurec_2026-12-30 inurec_labels_2026-12-30; do
  rclone copy gdrive:world-x_transfer/$b <dir>/$b && (cd <dir>/$b && md5sum -c MD5SUMS)
  tar -xf <dir>/$b/$b.tar -C world-x
  (cd world-x && md5sum -c --quiet <dir>/$b/$b.files.md5)
done
```

On this machine `data/m2f/openscene` is a symlink into PseudoMapTrainer. From the bundle it comes back as a plain
directory at the same path, which is the path the pickles name.

## Where the data sits

| Filesystem | Holds | Copy needed? |
|---|---|---|
| `/dev/md127` (this machine's disk) | code, `checkpoints/`, `data/index`, `data/moge3`, `data/m2f/{waymo,openscene}`, `outputs/` | yes: ~1,014 GB of the total |
| `/home1/irteam/data` (network mount `x3gov200`) | raw datasets, `data/m2f/{av2,nuscenes}` (114.3 GB) | only if the new machine does not mount it |

`/home1/irteam/data/instant-nurec` (2026-12-19) already holds two items: the `pmt-geo-av2-nusc-waymo-lora-lr10-outside-4ep`
`last.ckpt` (byte-identical) and `data/index/geo/av2_tracks`. The rest of the `/dev/md127` row has no second copy there.

## Code

`pmt-finetune` is pushed to `juyebshin/instant-nurec` (a public fork) with all of its work. The
`--proximity-render-dynamic` change, which this section listed as in progress on 2026-12-21, went in with `59ac2bf` on
2026-12-30. The generative completion roadmap is no longer in this repo: it moved to a private repo on 2026-12-31
(`76b660b`).

If later work is not pushed, archive it:

```bash
git diff HEAD --binary > $B/wip.patch
git ls-files -o --exclude-standard -z | tar --null -T - -cf $B/untracked.tar
```

Three things here are outside this repo's git: `../.claude/CLAUDE.md`, the Claude memory in
`~/.claude/projects/-home1-irteam-workspace-world-x-instant-nurec/memory/`, and the `sjy-inurec` environment record.
The parent repo `world-x` keeps copies of all three (`notes/claude/`, `envs/`; see its `docs/workspace-setup.md`).

## Checkpoints

A training `.ckpt` is about half optimizer state (pa-multiview: 0.90 GB weights + 0.89 GB optimizer; pq: 1.31 + 1.71).

| Checkpoint | GB | Why keep it |
|---|---|---|
| `checkpoints/pth/*.pth` (3 released) | 2.60 | every config initialises from one. Same sha256 as the Hugging Face `nvidia/instant-nurec` files, so a download also works |
| `pmt-openscene-full-sweeps-pamv-front3-lora-r128-outside-reproj-8ep` step 2000 | 1.79 | main pa-multiview run; six presence-split configs initialise from it |
| `pmt-openscene-full-sweeps-pqfront-lora-r128-outside-reproj-8ep` step 2000 | 3.02 | pq-front run |
| `pmt-openscene-full-sweeps-pqmv-front3-lora-r128-outside-reproj-8ep` step 2000 | 3.02 | pq-multiview run |
| `pmt-openscene-full-sweeps-pamv-front3-lora-r128-outside-8ep` step 2000 | 1.79 | baseline without reprojection |
| `pmt-openscene-presence-split-arm` step 500 | 1.79 | presence-split arm |
| `pmt-openscene-motion-sweeps-lora-lr10-outside` step 2216 | 1.73 | E2 and merge baseline |
| `pmt-geo-av2-nusc-waymo-lora-lr10-outside-4ep` `last.ckpt` (step 7000) | 1.73 | used by `docs/road-splat.md` |
| `pmt-openscene-overfit10-…-pamv-front3-lora-r128-outside{,-reproj}-8ep` step 2000 | 3.57 | 10-log comparison pair |
| PMT `RoGS/output/inurec_finetune/runs/pmt-av2-pilot-2ep` steps 1000 and 9000 | 4.73 | AV2 pilot baselines of `docs/PMT_FINETUNE.md` |
| **Total** | **25.75** | |

**Runs after this table:**
- pq-front `…-pqfront-lora-r128-outside-reproj-field-8ep`, in progress on 2026-12-20 and finished since;
- pq-front `…-reproj-field-12ep` and `…-outside20s-reproj-field-12ep`;
- pq-multiview front3 `…-reproj-field-8ep` and `…-outside20s-reproj-field-12ep`;
- the srnv run `…-pqmv-front3-…-reproj-field-srnv-12ep`, stopped at step ~2343. Despite its name it is pq-front on
  CAM_F0.

None of them is measured here. Of all the checkpoints, only the picks under "Copy on Google Drive" have been copied.

Skip the rest: smoke runs (45.3 GB), intermediate steps, and `last.ckpt` wherever the final step is kept. It is
byte-identical to the final step in every run except the presence-split arm, where both files are step 500.

Already gone from this machine, so configs and scripts that name them cannot run anywhere: `pmt-av2-nusc-2ep`,
`pmt-geo-av2-nusc-waymo-2ep`, `pmt-openscene-motion-4ep` and the other `overfit10` runs. Only their logs remain.

Optional: `checkpoints/moge-3-vitl/model.pt` (1.48 GB, relabeling only) and the torchvision VGG16 the LPIPS loss loads
(`~/.cache/torch/hub/checkpoints/vgg16-397923af.pth`, 0.55 GB). Both can be downloaded.

## Index pickles

| Tree under `data/index` | GB | Logs |
|---|---|---|
| `av2/{train,val,test}` | 0.74 | 695 |
| `nusc`, `nusc_pitchz` | 1.15 | 850 each |
| `geo/av2` (train is symlinks into `av2/`) | 0.16 | 845 |
| `geo/waymo` | 0.29 | 851 |
| `geo/{av2,nusc_pitchz,waymo}_tracks` | 4.45 | 845 / 653 / 851 |
| `geo/openscene` | 1.66 | 750 |
| `geo/openscene_sweeps` | 3.07 | 750 |
| `geo/openscene_sweeps_field` | 2.54 | 443 |
| `geo/nusc`, `geo/nusc_pitchz`, `geo/openscene*_T12`, `geo/openscene_sweeps{,_field}_T18` | 0.00 | symlinks only |
| **Total** | **14.06** | |

The pickles store **absolute paths** with two prefixes, `/home1/irteam/workspace/instant-nurec/` and
`/home1/irteam/workspace/world-x/instant-nurec/`. The `_T12` / `_T18` trees are absolute symlinks and the configs name
absolute paths too. "Restore" keeps all of them valid by recreating both paths.

## Labels

"Indexed" is the part the pickles reference. The rest is mostly held-out geo-test logs and frames outside the index runs.

| Depth (`data/moge3`) | GB | Files | Indexed GB |
|---|---|---|---|
| `align_depth/argoverse` | 335.0 | 224,693 | 283.6 |
| `align_depth/nuscene` | 70.1 | 204,894 | 70.1 |
| `align_depth/waymo` | 78.6 | 199,745 | 67.1 |
| `align_depth/openscene` | 343.1 | 1,084,408 | 288.7 |
| `field_depth/openscene` (v4, front 3 cameras) | 81.1 | 284,850 | 81.1 |
| `meta` (quality filters, scores) | 0.4 | 15 | |
| **Total** | **908.3** | **1,998,605** | **790.6** |

| Semantic masks (`data/m2f`, Mask2Former, Vistas v2 ids) | GB | Files | Indexed GB |
|---|---|---|---|
| `av2` | 85.0 | 2,241,050 | 71.7 |
| `nuscenes` | 29.2 | 1,392,122 | 24.6 |
| `waymo` | 27.5 | 990,340 | 23.5 |
| `openscene` | 35.1 | 1,084,408 | 29.3 |
| **Total** | **176.8** | **5,707,920** | **149.0** |

## Raw data

Re-download these under your own registration, or use the network mount if the new machine has it. File names and
directory layout must match, because the pickles name every image.

| Dataset | On disk, GB | Images the indexes read, GB | Note |
|---|---|---|---|
| AV2 | 1,123.7 | 675.6 | |
| nuScenes | 502.1 | 177.9 | |
| Waymo, converted (`waymo_ns`) | 750.5 | 306.4 | made from the 2,110 GB of tfrecords by `tools/moge_labels/run_waymo.sh`; copying it avoids the conversion |
| OpenScene + nuPlan 10 Hz sweeps | 3,822.3 | 955.4 | 2 Hz: `scripts/data/download/download_openscene.sh` (copied from DVGT); sweeps: `scripts/data/fetch_openscene_sweeps.py --logs scripts/data/openscene_lvpgh_logs.txt` (240 logs) |

`docs/prepare_data.md` has the sources and what a re-export needs beyond the images. `data/ncore_demo` (2.2 GB) is one
NCore demo clip.

## Smaller set: current OpenScene front-camera work

Enough for the `pmt_openscene_full_sweeps_*` configs and E2, which use `CAM_F0` / `L0` / `R0` only:

| What | GB |
|---|---|
| Checkpoints, index and `outputs` text, as above (with the run in progress) | 43.3 |
| `data/moge3`: `meta`, `field_depth`, and `align_depth/openscene/*/CAM_{F0,L0,R0}` | 207.7 |
| `data/m2f/openscene/*/seg_CAM_{F0,L0,R0}` | 14.0 |
| **Total without images** | **~265** |
| Images: `sensor_blobs/{sweeps,trainval}/<log>/CAM_{F0,L0,R0}` of the 240 logs in `scripts/data/openscene_lvpgh_logs.txt` | 420.9 |

It leaves out the other 5 cameras, AV2, nuScenes and Waymo, so no multi-rig training.

This is the set now on Google Drive, with one difference: instead of the table's checkpoints, it holds the 4 picked under
"Copy on Google Drive". With logs, index and text that bundle is 20.5 GB; the labels bundle is 223.6 GB.

## Not worth copying

- `outputs/` beyond the text files: 436.6 GB of PLY, NPZ, proximity sidecars, PNG and video, remade by the export and
  eval scripts from the checkpoints above. `outputs/gfm` and `outputs/gfm_z0` (195 GB) also hold SAM3 teacher results.
  If the GFM work continues, check them first, and take `/home1/irteam/data/gfm` (0.5 GB).
- `.cache/` (gsplat builds; rebuilt for the new GPU) and the 12 GB conda env (recreate it, below).

## Make the archives

The labels are 7.7 M small PNGs, so pack them into one tar per tree instead of copying files one by one. PNGs do not
compress further, so do not add `-z`. Staging all of it needs ~1.13 TB; `/dev/md127` had 13 TB free.

```bash
cd /home1/irteam/workspace/world-x/instant-nurec
B=/home1/irteam/backup-inurec; mkdir -p $B; T=checkpoints/training
PILOT=/home1/irteam/workspace/PseudoMapTrainer/RoGS/output/inurec_finetune

# checkpoints (25.8 GB), run logs and resolved configs
S2000="checkpoints/epoch=epoch=07-step=step=2000.ckpt"
tar -cf $B/checkpoints.tar checkpoints/pth \
  $T/pmt-openscene-full-sweeps-{pamv-front3,pqfront,pqmv-front3}-lora-r128-outside-reproj-8ep/"$S2000" \
  $T/pmt-openscene-full-sweeps-pamv-front3-lora-r128-outside-8ep/"$S2000" \
  $T/pmt-openscene-overfit10-sweeps-pamv-front3-lora-r128-outside{,-reproj}-8ep/"$S2000" \
  "$T/pmt-openscene-presence-split-arm/checkpoints/epoch=epoch=01-step=step=500.ckpt" \
  "$T/pmt-openscene-motion-sweeps-lora-lr10-outside/checkpoints/epoch=epoch=04-step=step=2216.ckpt" \
  $T/pmt-geo-av2-nusc-waymo-lora-lr10-outside-4ep/checkpoints/last.ckpt
find $T -type f ! -name '*.ckpt' -print0 | tar --null -T - -cf $B/run_logs.tar
tar -C $PILOT -cf $B/av2_pilot.tar logs \
  "runs/pmt-av2-pilot-2ep/checkpoints/epoch=epoch=00-step=step=1000.ckpt" \
  "runs/pmt-av2-pilot-2ep/checkpoints/epoch=epoch=01-step=step=9000.ckpt"

# index (14.1 GB): no -h, so the symlink trees stay symlinks
tar -C data -cf $B/index.tar index

# labels (1,085 GB): -h for m2f, whose four entries are symlinks
for d in meta field_depth align_depth/{argoverse,nuscene,waymo,openscene}; do
  tar -C data/moge3 -cf $B/moge3_${d//\//_}.tar $d; done
for d in av2 nuscenes waymo openscene; do tar -C data/m2f -chf $B/m2f_$d.tar $d; done

# scripts, results and logs kept in gitignored directories (0.4 GB)
find outputs results -type f \( -name '*.py' -o -name '*.sh' -o -name '*.yaml' -o -name '*.json' -o -name '*.jsonl' \
  -o -name '*.md' -o -name '*.txt' -o -name '*.log' -o -name '*.csv' \) -print0 | tar --null -T - -cf $B/outputs_text.tar

# environment record
conda list -n sjy-inurec --explicit > $B/conda_explicit.txt
$(conda info --base)/envs/sjy-inurec/bin/python -m pip freeze > $B/pip_freeze.txt    # `conda run` fails in this env

(cd $B && sha256sum * > SHA256SUMS)
rsync -a --partial --info=progress2 $B/ <user>@<new-host>:<dir>/    # rerun to resume
```

Add the "Code" archives above if the work is not pushed. Packing reads ~1.1 TB from the disk the training jobs also
read from, so run one tar at a time, detached, with a log.

## Restore

Recreate the same absolute paths on the new machine (needs permission to create `/home1`). Then the pickles, symlinks and
configs work unchanged. Otherwise the `img` / `seg` / `depth` paths in every pickle, the absolute symlinks and the
`full:` / `index_paths:` entries in the configs all have to be rewritten.

```bash
mkdir -p /home1/irteam/workspace/world-x && cd /home1/irteam/workspace
git clone -b pmt-finetune git@github.com:juyebshin/instant-nurec.git world-x/instant-nurec
ln -s world-x/instant-nurec instant-nurec                    # the second prefix the pickles use
cd world-x/instant-nurec                                     # if not pushed: git apply wip.patch; tar -xf untracked.tar

B=<dir>; (cd $B && sha256sum -c SHA256SUMS)
mkdir -p data/moge3/align_depth data/m2f
for f in checkpoints run_logs outputs_text; do tar -xf $B/$f.tar; done
tar -C data -xf $B/index.tar
for f in $B/moge3_*.tar; do tar -C data/moge3 -xf $f; done
for f in $B/m2f_*.tar; do tar -C data/m2f -xf $f; done
for d in av2 nuscenes waymo_ns openscene; do ln -sfn <raw data>/$d data/$d; done
```

`av2_pilot.tar` belongs under PseudoMapTrainer `RoGS/output/inurec_finetune/`. For the environment, follow
`.claude/skills/inurec-env/SKILL.md` and `tools/index_export/README.md`, with `pip_freeze.txt` as the version record
(gsplat and nvdiffrast are pinned git commits there). `instant_nurec` itself is an editable install from the clone.

Check that every file the first pickle of each tree names is present (trees whose data you did not copy will report missing):

```bash
python - <<'E'
import glob, os, pickle
for tree in sorted(glob.glob("data/index/geo/*/*/")):
    pkl = sorted(glob.glob(tree + "*.pkl"))[0]
    frames = [f for cam in pickle.load(open(pkl, "rb"))["frames"].values() for f in cam]
    paths = [f[k] for f in frames for k in ("img", "seg", "depth") if f.get(k)]
    print(f"{tree:48s} {len(paths):7d} files, {sum(not os.path.exists(p) for p in paths)} missing")
E
```

Then run one smoke config on a GPU before any long job.

## Terms

The labels and fine-tuned checkpoints carry the terms of the datasets and models they came from (AV2, nuScenes, Waymo,
OpenScene / nuPlan, MoGe-3, Mask2Former / Mapillary Vistas, NVIDIA weights); see `.claude/rules/data-licensing.md`.
Check them before putting a copy on storage other people can reach. The Drive bundles' READMEs repeat this and say to keep
the folder unshared.
