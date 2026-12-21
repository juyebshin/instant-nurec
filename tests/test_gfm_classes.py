"""CPU tests for tools/gfm/classes/check_maps.py: the real maps pass, deliberately broken maps fail."""

import subprocess
import sys

from pathlib import Path

import yaml


CLASSES = Path(__file__).resolve().parents[1] / "tools" / "gfm" / "classes"
CHECK = CLASSES / "check_maps.py"


def _run(*maps: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(CHECK), *map(str, maps)], check=False, capture_output=True, text=True)


def test_real_maps_pass():
    r = _run()
    assert r.returncode == 0, r.stdout


def _broken(tmp_path: Path, name: str, edit) -> Path:
    m = yaml.safe_load((CLASSES / name).read_text())
    edit(m)
    out = tmp_path / name
    out.write_text(yaml.safe_dump(m))
    return out


def test_eval_class_without_source_fails(tmp_path):
    def drop(m):
        m["list_to_eval"]["traffic_island"] = "ignore"  # other_flat loses its only source

    r = _run(_broken(tmp_path, "map_nuscenes_lidarseg.yaml", drop))
    assert r.returncode == 1
    assert "other_flat" in r.stdout


def test_unmapped_list_class_fails(tmp_path):
    def drop(m):
        del m["list_to_eval"]["pedestrian"]

    r = _run(_broken(tmp_path, "map_occ3d.yaml", drop))
    assert r.returncode == 1
    assert "pedestrian" in r.stdout


def test_unknown_eval_target_fails(tmp_path):
    def bad(m):
        m["list_to_eval"]["car"] = "automobile"

    r = _run(_broken(tmp_path, "map_occ3d.yaml", bad))
    assert r.returncode == 1
    assert "automobile" in r.stdout
