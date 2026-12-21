# Downloading KITTI, DDAD and OpenScene for DVGT

*Copied on 2026-12-21 from `/home1/irteam/workspace/DVGT/tools/data_process/download/`, where these files are not in
git; this note is the only change. The
OpenScene trainval data on this machine (`/home1/irteam/data/openscene`, `data/openscene` here) was fetched with
`download_openscene.sh`; the 10 Hz sweeps for the 240 logs in `../openscene_lvpgh_logs.txt` come from
`../fetch_openscene_sweeps.py`. Paths below such as `tools/data_process/` and `public_datasets/` are DVGT's.*

Standalone bash scripts (no repo imports, no Python environment needed) that fetch the raw datasets the DVGT
data pipeline (`tools/data_process/main.py`) reads, laid out the way its loaders expect. Copy this folder to the
data machine and run it there; everything lands under `DATA_ROOT` (default `~/data`).

| script | source | download | layout under `$DATA_ROOT` | read by |
|---|---|---|---|---|
| `download_kitti.sh` | KITTI raw, 156 drives + calib (S3) | 196.6 GB + 14.2 GB depth labels | `kitti/<date>/<drive>_sync/`, `kitti/official_depth_annotation/{train,val}/` | `dataloaders/kitti_loader.py` |
| `download_ddad.sh` | `DDAD.tar` (TRI S3, md5 checked) | 275.3 GB | `ddad/ddad_train_val/{ddad.json,000000..000199}` | `dataloaders/ddad_loader.py` |
| `download_openscene.sh trainval` | OpenScene v1.1 (Hugging Face), 200 shards | 2.12 TB + 7.05 GB metadata | `openscene/{meta_datas,navsim_logs,sensor_blobs}/` | `dataloaders/open_scene_loader.py`, NavSim |
| `download_openscene.sh test` | same, 32 shards | 221 GB + 0.48 GB metadata | same | same (DVGT validates on OpenScene test) |

Space on disk after extraction is about the download size (images and point clouds are already compressed), plus
`JOBS` archives in flight. DDAD needs ~550 GB while it extracts (tar + contents) unless run with `STREAM=1`.

## Requirements

bash >= 4.3, curl, tar, gzip, unzip, md5sum, python3 (standard library only, used by the OpenScene link step).
Optional: `aria2c` for multi-connection downloads — worth it for DDAD, which is a single 275 GB file
(single connection measured ~14 MB/s, i.e. ~5.5 h; `conda install -c conda-forge aria2` works without root).

## Run (on the data machine)

```bash
cd download            # this folder
tmux new -s dl         # downloads take hours; keep them out of an ssh session's lifetime

DATA_ROOT=~/data JOBS=8 bash download_kitti.sh
DATA_ROOT=~/data bash download_ddad.sh                      # or STREAM=1 if short on space
DATA_ROOT=~/data JOBS=8 bash download_openscene.sh test
DATA_ROOT=~/data JOBS=8 bash download_openscene.sh trainval # or a subset first, e.g. SHARDS=0-49
```

* **Resumable and idempotent.** Each archive is size-checked against the server, extracted, deleted, and marked
  done in `$DATA_ROOT/.download_markers/`. After any interruption or a reported failure, rerun the same command:
  finished archives are skipped and partial ones resume.
* **OpenScene subsets.** Camera shard *i* and LiDAR shard *i* hold the same logs. `SHARDS=a-b` fetches a range;
  rerun later with another range to extend. Only logs whose camera *and* LiDAR shards both finished are linked
  into `navsim_logs/<split>/` and `sensor_blobs/all_sensor_blobs/`, so DVGT never sees a log with missing files.
  ~10.6 GB per trainval shard pair; 200 pairs hold 1,310 logs (6-7 each).
* **Hugging Face rate limits.** If OpenScene downloads stall or return 429, set `HF_TOKEN=hf_...` (sent only to
  huggingface.co).
* `KEEP_ARCHIVES=1` keeps the archives; `VERIFY=0` skips DDAD's md5 pass.

Each script ends with a count to compare against: KITTI 156 drives / 310 image_02+03 folders (two drives lack a
camera upstream) / 138+13 depth annotation drives; DDAD 200 scenes and `ddad.json`; OpenScene the number of usable logs out of the metadata.

## Make the data visible to DVGT (on the training machine)

The loaders read `public_datasets/<name>` (see each loader's `data_root`). If the data machine writes to the same
`~/data` the training machine sees, link it, as was done for Argoverse 2:

```bash
cd /path/to/DVGT
ln -s ~/data/kitti     public_datasets/kitti
ln -s ~/data/ddad      public_datasets/ddad
ln -s ~/data/openscene public_datasets/openscene
```

Otherwise copy first, e.g. `rsync -a --info=progress2 datamachine:data/openscene ~/data/` (`-a` keeps the
OpenScene symlinks, which are relative, so the tree can move as a whole).

Then follow `docs/data_preparation.md` for each dataset (depth generation, filtering). In the `sjy-dvgt-data`
environment the loaders' dependencies are present (`pykitti`, `dgp`, `open3d`). Gotcha already hit on nuScenes:
`filter_data/evaluate.py`'s default `--storage_pred_depth_path` / `--storage_proj_depth_path` lack the
`public_datasets/` prefix the loaders write under (and the pred-depth default names `moge_v2_large_correct_focal`
where the loaders write `moge_v2_large`), so pass both explicitly.

## Licences

All three are non-commercial: KITTI CC BY-NC-SA 3.0, DDAD CC BY-NC-SA 4.0, OpenScene (derived from nuPlan) under
nuPlan's non-commercial terms. Use within the approval that covers this project's training data.
