"""Check the class lists and their maps. Exit 0 iff class_list_v0, v1 and v2 have the same class names in the same order
(the maps serve both), every class has >= 1 prompt and no prompt serves two classes, and, for every map file, every
eval class has >= 1 source list class and every list class is mapped to an eval class or 'ignore' (and nothing else is
mapped).

    python tools/gfm/classes/check_maps.py [map.yaml ...]   # default: every map_*.yaml here
"""

import sys

from pathlib import Path

import yaml


HERE = Path(__file__).resolve().parent
MAX_CLASSES = 31


def check_class_list(path: Path) -> list[str]:
    errors = []
    cl = yaml.safe_load(path.read_text())
    names = [c["name"] for c in cl["classes"]]
    if len(names) > MAX_CLASSES:
        errors.append(f"{path.name}: {len(names)} classes > {MAX_CLASSES}")
    if len(set(names)) != len(names):
        errors.append(f"{path.name}: duplicate class names")
    seen = {}
    for c in cl["classes"]:
        prompts = c["prompts"] if "prompts" in c else [c.get("prompt", "")]
        if not prompts or not all(str(p).strip() for p in prompts):
            errors.append(f"{path.name}: class {c['name']} has an empty prompt list or prompt")
        for p in prompts:
            if seen.setdefault(p, c["name"]) != c["name"]:
                errors.append(f"{path.name}: prompt '{p}' serves {seen[p]} and {c['name']}")
    return errors


def check_map(path: Path, list_names: list[str]) -> list[str]:
    errors = []
    m = yaml.safe_load(path.read_text())
    eval_classes = m["eval_classes"]
    if len(set(eval_classes)) != len(eval_classes):
        errors.append(f"{path.name}: duplicate eval classes")
    mapping = m["list_to_eval"]
    for n in list_names:
        if n not in mapping:
            errors.append(f"{path.name}: list class '{n}' is neither mapped nor 'ignore'")
    for n, target in mapping.items():
        if n not in list_names:
            errors.append(f"{path.name}: mapped class '{n}' is not in the class list")
        elif target != "ignore" and target not in eval_classes:
            errors.append(f"{path.name}: '{n}' maps to unknown eval class '{target}'")
    sources = {t for t in mapping.values() if t != "ignore"}
    for e in eval_classes:
        if e not in sources:
            errors.append(f"{path.name}: eval class '{e}' has no source list class")
    raw = m.get("raw_to_eval")
    if raw is not None:
        for r, target in raw.items():
            if target != "ignore" and target not in eval_classes:
                errors.append(f"{path.name}: raw class '{r}' maps to unknown eval class '{target}'")
    return errors


def main(argv: list[str]) -> int:
    lists = [HERE / f"class_list_v{i}.yaml" for i in range(3)]
    maps = [Path(a) for a in argv] or sorted(HERE.glob("map_*.yaml"))
    errors = [e for cl in lists for e in check_class_list(cl)]
    names = [[c["name"] for c in yaml.safe_load(cl.read_text())["classes"]] for cl in lists]
    if any(n != names[0] for n in names):
        errors.append("the class lists differ in class names or order")
    list_names = names[0]
    for p in maps:
        errors += check_map(p, list_names)
    for e in errors:
        print("FAIL", e)
    if not errors:
        print(f"OK: {len(list_names)} list classes, {len(maps)} maps ({', '.join(p.name for p in maps)})")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
