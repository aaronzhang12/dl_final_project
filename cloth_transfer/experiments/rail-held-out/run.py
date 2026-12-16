import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "rail-target-probes"))
import collect
from prepare import manifest, read, write

design = read(here / "design.json")
out = collect.project / read(here / "provenance.json")["output_directory"]
materials = {
    f"s{round(100 * stretch):02d}-b{round(1000 * bend):03d}": dict(stretch=stretch, bend=bend, split="test")
    for stretch in design["stretch_values"]
    for bend in design["bend_values"]
}


def material_plan(name):
    return dict(design, materials={name: materials[name]})


def record(name):
    collect.main(material_plan(name), out / name)


def check_lock():
    lock = out / "locked-design.json"
    if lock.exists() and read(lock) != design:
        raise ValueError("Run directory already has a different design")
    for field in ("releases", "goals", "repeats"):
        if design[field] != collect.plan[field]:
            raise ValueError(f"Test {field} differ from validation")
    fixed = read(collect.experiment / "results.json")["fixed_release_by_goal"]
    if design["fixed"] != [fixed[str(goal)] for goal in design["goals"]]:
        raise ValueError("Test defaults differ from training-selected releases")
    for key, expected in design["checkpoints"].items():
        path = collect.output / key / "predictor.pt"
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checkpoint mismatch for {key}")
    if not lock.exists():
        out.mkdir(parents=True, exist_ok=True)
        write(lock, design)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    check_lock()
    if args.prepare:
        for name in materials:
            manifest(material_plan(name), out / name)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(record, materials))
