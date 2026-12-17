"""Write a deterministic draft, not permission to collect the main dataset."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cloth_transfer.data.splits import make_splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    excluded = []
    for name in ("material_screen.json", "material_screen_v2.json", "fold_pilot.json"):
        plan = json.loads((ROOT / "configs" / name).read_text())
        excluded.extend(case["stiffness"] for case in plan["cases"])
    manifest = make_splits(excluded)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(manifest, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
