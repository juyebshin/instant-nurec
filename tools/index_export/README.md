# Index export (AV2 / nuScenes / Waymo / OpenScene)

Writes the per-log index pickles that `PMTIndexDataset` (`instant_nurec/datasets/pmt_index.py`) reads. The
pickle format and what the loader does with it are described in that module's docstring and in
`docs/PMT_FINETUNE.md`.

| File | What |
|---|---|
| `export_index.py` | one pickle per log / scene / OpenScene geo run: `--dataset {av2,nusc,waymo,openscene} --scenes ... --out-dir ...` |
| `pitch_z.py` | nuScenes ego z from pitch integration (`export_index.py --nusc-pitch-z`, off by default): nuScenes ego poses have z = 0 everywhere; PMT's `compute_pitch_z` |
| `tracks.py` | annotated 3D boxes of nuScenes / AV2 / Waymo as index `tracks` (`export_index.py --tracks`, off by default), in OpenScene's format; people and ridden cycles take the loader's always-dynamic names |
| `semantic_lut.py` | Mapillary Vistas v2 id → `KelvinSemanticClass`, stored in every pickle as `semantic_lut` |
| `field_depth.py` | OpenScene keyframe depth labels re-fitted to accumulated LiDAR, pixels the LiDAR does not support or conflicts with written as 0 and images that fail DVGT's quality filter written all 0 (2026-12-17, v3 2026-12-18), and index copies that point at them; method, evaluation and threshold in its docstring |
| `quality_filter.py` | the per-image filter `field_depth.py --quality-filter` reads, from DVGT's OpenScene scores (2026-12-18): DVGT's `openscene_moge3` criteria without the three whose flagged images have no worse field labels (shift, valid ratio, uv std); `--dvgt` keeps all of them and reproduces DVGT's parquet |
| `../../scripts/index/export_{av2,nusc,geo,geo_tracks,openscene,openscene_field}.sh` | batch export into `data/index/` (`INDEX_DIR`, `JOBS` override) |

The index tree is `data/index/` (gitignored): `av2/{train,val,test}`, `nusc/{train,val}`, `nusc_pitchz/{train,val}`,
`geo/{av2,nusc,nusc_pitchz,waymo,openscene}/{train,val}`. `geo/av2/train` and `geo/nusc{,_pitchz}/*` are relative
symlinks into `av2/` and `nusc{,_pitchz}/`. `nusc_pitchz` (2026-12-05, `PITCH_Z=1 export_nusc.sh`) differs from `nusc`
only in the ego z of `rig.T_ego_world` (and in the image path prefix, which a re-export writes as the resolved
`workspace/world-x/instant-nurec`; the old `workspace/instant-nurec` is a symlink to it). Run order for a full rebuild: `export_av2.sh`, `export_nusc.sh`, then `export_geo.sh`;
`export_openscene.sh` is independent.

`geo/{av2,nusc_pitchz,waymo}_tracks/{train,val}` (2026-12-05, `export_geo_tracks.sh`, after `export_geo.sh` and
`PITCH_Z=1 export_nusc.sh`): the same logs as `geo/{av2,nusc_pitchz,waymo}`, real files, each pickle equal to its
source plus `tracks`. They are separate trees because tracks change training: with `outside_supervision` on, the
loader masks moving boxes in the outside frames whenever a pickle has tracks, so the trees that existing configs read
stay as they were. The box sources: nuScenes `sample_annotation` (2 Hz keyframes, lifted by the pitch-integrated z),
AV2 `annotations.feather` (10 Hz; none on the 103 geo-train and 19 geo-val logs of the official test split, which get
`tracks = {}`), Waymo `waymo_ns/<segment>/annotation.json` (10 Hz, from the raw labels by
`tools/moge_labels/preprocess/waymo.py`).

`geo/openscene_sweeps_field/train` and `geo/openscene_sweeps_field_T18/train` (2026-12-17,
`export_openscene_field.sh`, after `SWEEPS=1 export_openscene.sh`): each pickle equals its `geo/openscene_sweeps/train`
source except `frames[cam][k]["depth"]` and a `depth_labels` provenance dict. CAM_F0 / L0 / R0 keyframes point at
`data/moge3/field_depth/openscene/<run>/<camera>/<image>.png`, and the other cameras have `depth = None`, so a config
that asks for them fails at sampling instead of mixing label sets. The `_T18` tree holds symlinks to the runs that
`openscene_sweeps_T18/train` lists. It is a separate tree because the labels change training. The labels derive from
the MoGe-3 labels and OpenScene LiDAR and add no new source; they carry the terms of both.

## Environment

`sjy-inurec`. The AV2 and nuScenes readers use `av2==0.2.1` and `nuscenes-devkit==1.1.11` (the versions
`sjy-rogs` had), installed into `sjy-inurec` on 2026-11-25 with `--no-deps`, plus their runtime deps:
`pyarrow==17.0.0 pyquaternion==0.9.9 matplotlib shapely descartes cachetools fire pycocotools scikit-learn
numba pyproj rich click joblib av tqdm`. Nothing already in the env changed version. `opencv-python` was
deliberately left out: it would replace the env's `cv2` (opencv-python-headless 4.10.0.84), which the
dataloader uses for undistortion and resizing. `pip check` therefore reports the devkits' unmet
`opencv-python`, `nox`, `matplotlib<3.6` and `Shapely<2` requirements; the exporter's code paths don't need
them.

## Provenance

- Moved on 2026-11-25 from PseudoMapTrainer `RoGS/scripts/inurec_finetune_index.py` (untracked in that repo)
  and the launch scripts in its gitignored `RoGS/output/inurec_finetune/logs/` (`export_av2_all.sh`,
  `export_nusc_all.sh`, `export_geo.sh`, `export_openscene.sh`). Changes: repo-relative paths, `sjy-inurec`
  instead of `sjy-rogs`, the LUT read from `semantic_lut.py`, `INDEX_DIR` / `JOBS`. Export logic unchanged.
- `semantic_lut.py` is the PMT exporter's LUT written out as a table. Its map classes follow RoGS's
  `MapillaryVistasV2` remap (AGPL-3.0 in PMT); only the resulting id → class assignment is recorded here.
- Check of the move: every existing pickle (AV2 695, nuScenes 850, geo AV2 val 150, Waymo 851, OpenScene
  750, plus the geo symlinks) was re-exported with this code and compared field by field with the pickle in
  use. See `docs/PMT_FINETUNE.md` for the result.
