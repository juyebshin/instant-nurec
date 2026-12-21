"""Write the dev / eval-10 / eval-99 scene lists of the Gaussian FM plan (tools/gfm/scenes/*.txt, one scene name per line).

eval99: the 99 geo-val nuScenes scenes (data/index/geo/nusc/val/<scene>.pkl), sorted.
eval10: FORCED (scene-0925, scene-0183, scene-0315, scene-0927, the four F0-failing scenes) plus 6 scenes drawn from
        the other 95 geo-val scenes. The draw is stratified:
          stratum = (log location from nuScenes log.json, adverse), adverse = scene.json description contains
          'night' or 'rain' (case-insensitive);
          allocation = largest-remainder proportional to stratum size among the 95, 6 scenes in total, remainder
          ties broken by stratum key order (location, adverse);
          within a stratum: numpy.random.default_rng(0).choice over the stratum's sorted scene names, strata visited
          in sorted key order with ONE rng shared across the draw (so the result is a pure function of the lists).
        The file is sorted.
dev:    2 geo-train scenes (data/index/geo/nusc/train), numpy.random.default_rng(0).choice over the sorted names.
        Disjoint from geo-val by construction (asserted).
Reruns are byte-identical.

    python tools/gfm/scenes.py
"""

import json

from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[2]
META = REPO / "data" / "nuscenes" / "v1.0-trainval"
INDEX = REPO / "data" / "index" / "geo" / "nusc"
OUT = Path(__file__).resolve().parent / "scenes"
FORCED = ["scene-0925", "scene-0183", "scene-0315", "scene-0927"]
N_EVAL10_DRAWN = 6
N_DEV = 2


def _names(split: str) -> list[str]:
    return sorted(p.stem for p in (INDEX / split).glob("*.pkl"))


def stratum_of(name: str, scenes: dict, logs: dict) -> tuple[str, bool]:
    s = scenes[name]
    adverse = any(w in s["description"].lower() for w in ("night", "rain"))
    return logs[s["log_token"]]["location"], adverse


def allocate(sizes: dict, total: int) -> dict:
    """Largest-remainder proportional allocation; remainder ties broken by stratum key order."""
    n = sum(sizes.values())
    quota = {k: total * v / n for k, v in sizes.items()}
    alloc = {k: int(q) for k, q in quota.items()}
    order = sorted(sizes, key=lambda k: (-(quota[k] - alloc[k]), k))
    for k in order[: total - sum(alloc.values())]:
        alloc[k] += 1
    return alloc


def build() -> dict[str, list[str]]:
    scenes = {s["name"]: s for s in json.loads((META / "scene.json").read_text())}
    logs = {x["token"]: x for x in json.loads((META / "log.json").read_text())}
    val, train = _names("val"), _names("train")
    assert len(val) == 99 and not set(val) & set(train)
    assert all(f in val for f in FORCED)

    rest = [n for n in val if n not in FORCED]
    strata: dict[tuple[str, bool], list[str]] = {}
    for n in rest:
        strata.setdefault(stratum_of(n, scenes, logs), []).append(n)
    alloc = allocate({k: len(v) for k, v in strata.items()}, N_EVAL10_DRAWN)
    rng = np.random.default_rng(0)
    drawn = []
    for k in sorted(strata):
        if alloc[k]:
            drawn += list(rng.choice(strata[k], alloc[k], replace=False))
    eval10 = sorted(FORCED + [str(n) for n in drawn])

    dev = sorted(str(n) for n in np.random.default_rng(0).choice(train, N_DEV, replace=False))
    assert not set(dev) & set(val)
    return {"dev": dev, "eval10": eval10, "eval99": val}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for name, lst in build().items():
        (OUT / f"{name}.txt").write_text("".join(n + "\n" for n in lst))
        print(name, len(lst), " ".join(lst) if len(lst) <= 10 else "")


if __name__ == "__main__":
    main()
