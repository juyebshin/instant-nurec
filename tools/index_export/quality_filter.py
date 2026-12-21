"""Per-image quality filter for the OpenScene field labels, from DVGT's scores (2026-12-18).

DVGT (``tools/data_process/filter_data/filter_data.py``, thresholds ``openscene_moge3``) flags an image
(``use_lidar_proj_depth``) when MoGe-3's raw depth scores badly against the image's own LiDAR. The field labels
(``field_depth.py``) are re-fitted to the LiDAR, so only the criteria whose flagged images also have worse field labels
are kept. That was measured on 1,809 sampled T18 front3 keyframes: the conflict of the field label with the LiDAR on the
pixels the support mask keeps, plus a visual check of each group
(gitignored ``outputs/merge_diag/label_consistency/filter_tune.py``, RESULTS.md "Tuning DVGT's image filter").

Kept (default):
  - abs rel > 0.2448 or delta < 0.6986: flagged images have 2x the conflict of passing ones (4x within 20 m);
  - scale outside 0.8120-1.2319. Below 0.812 the labels are worse. Above 1.232 they are not, but the user chose to
    keep DVGT's band (it rejects the LED-billboard keyframe 01631 CAM_L0 k120);
  - fewer than 3184 LiDAR pixels (no T18 front3 keyframe is that sparse).
Dropped (no worse than passing images, flat across their deciles; ``--dvgt`` restores them):
  - shift outside -2.3132-2.0087;
  - valid ratio < 99.12: LiDAR pixels where MoGe-3 has no depth, e.g. thin poles against the sky. This is coverage,
    not correctness;
  - LiDAR uv std < 84.4058: LiDAR concentrated in a band. The support mask already zeroes the unsupported pixels.

The output has the format ``field_depth.py --quality-filter`` reads: ``filename``, ``use_lidar_proj_depth`` (True =
failed, the image is written all 0), one boolean column per criterion, and the thresholds in the parquet metadata.

    python tools/index_export/quality_filter.py --scores data/moge3/meta/filter_scores/openscene_lvpgh.parquet \\
        --out data/moge3/meta/moge_pred_filter_parquet/openscene_lvpgh_field.parquet
"""

from __future__ import annotations

import argparse
import json

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


# DVGT filter_data.py "openscene_moge3"; None disables a criterion
DVGT = {"abs_rel_max": 0.2448, "delta_min": 0.6986, "scale_min": 0.8120, "scale_max": 1.2319, "shift_min": -2.3132,
        "shift_max": 2.0087, "valid_ratio_min": 99.12, "proj_num_min": 3184, "uv_std_min": 84.4058}
FIELD = {**DVGT, "shift_min": None, "shift_max": None, "valid_ratio_min": None, "uv_std_min": None}


def flag(s: pd.DataFrame, th: dict) -> pd.DataFrame:
    """One boolean column per criterion (True = fails it); a criterion whose thresholds are None never fails."""
    def out(col: str, lo: float | None, hi: float | None) -> pd.Series:
        f = pd.Series(False, index=s.index)
        if lo is not None:
            f |= s[col] < lo
        if hi is not None:
            f |= s[col] > hi
        return f

    return pd.DataFrame({
        "fail_abs_rel_delta": out("Abs Rel", None, th["abs_rel_max"]) | out("δ < 1.25", th["delta_min"], None),
        "fail_scale": out("scale", th["scale_min"], th["scale_max"]),
        "fail_shift": out("shift", th["shift_min"], th["shift_max"]),
        "fail_valid_ratio": out("valid_ratio", th["valid_ratio_min"], None),
        "fail_proj_num": out("proj_depth_valid_num", th["proj_num_min"], None),
        "fail_uv_std": out("proj_depth_uv_std", th["uv_std_min"], None),
    })


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scores", required=True, help="DVGT evaluate.py --eval_align_depth scores (csv or parquet)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dvgt", action="store_true",
                    help="all of DVGT's openscene_moge3 criteria (reproduces its parquet)")
    args = ap.parse_args()
    s = pd.read_parquet(args.scores) if args.scores.endswith(".parquet") else pd.read_csv(args.scores)
    th = DVGT if args.dvgt else FIELD
    f = flag(s, th)
    out = pd.concat([s[["filename"]], f], axis=1)
    out["use_lidar_proj_depth"] = f.any(axis=1)
    meta = {"thresholds": th, "scores": str(Path(args.scores).resolve()), "rule": "dvgt" if args.dvgt else "field"}
    table = pa.Table.from_pandas(out, preserve_index=False)
    table = table.replace_schema_metadata({**(table.schema.metadata or {}), b"quality_filter": json.dumps(meta)})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, args.out)
    print(f"{len(out)} images, {100 * out.use_lidar_proj_depth.mean():.2f} % fail -> {args.out}")
    print("  " + ", ".join(f"{c[5:]} {100 * f[c].mean():.2f} %" for c in f.columns))


if __name__ == "__main__":
    main()
