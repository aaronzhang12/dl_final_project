"""Bounded isolated task episodes; legacy Python 3.6 compatible."""

import argparse
import json
import subprocess
import shutil
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cloth_transfer.control.task_screen import batch_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    if plan["cases"] != batch_plan(plan["batch"]):
        raise ValueError("Plan differs from predefined batch")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2))
    if plan['batch'] == 'placement_completion':
        source = Path.home() / 'scratch/cloth-transfer/runs/task-screen-9106967/screen/start-bend_soft-r1.npz'
        expected = json.loads((ROOT / 'configs/task_screen/placement_completion_source.json').read_text())
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected['start_sha256']:
            raise ValueError('Original suspended state changed')
        shutil.copy2(str(source), str(args.output / source.name))
    rows = []
    for case in plan["cases"]:
        name = "-".join(case[key] for key in ("task", "material", "variant"))
        if plan["batch"] in ("layfold_refine", "suspended_fold", "suspended_speed", "suspended_timing", "placement_sweep_smoke", "placement_grid", "placement_completion"):
            name += "-repeat-" + str(case["repeat"])
        config = args.output / (name + ".json")
        extra = []
        if plan["batch"] in ("placement_height", "placement_sweep_smoke", "placement_grid", "placement_completion"):
            extra = ["--shared-start", str(args.output / ("start-" + case["material"] + ("-r" + str(case["repeat"]) if case.get("placement_family") else "") + ".npz"))]

        config.write_text(json.dumps(case, indent=2))
        print("Running " + name, flush=True)
        with (args.output / (name + ".log")).open("w") as handle:
            try:
                result = subprocess.run(["bash", str(ROOT / "scripts/softgym.sh"), "task",
                                         "--config", str(config), "--output", str(args.output / name)] + extra,
                                        stdout=handle, stderr=subprocess.STDOUT, timeout=120)
                exit_code = result.returncode
            except subprocess.TimeoutExpired:
                exit_code = 124
        row = {key: case[key] for key in ("task", "material", "variant", "repeat")}
        row.update(episode=name, exit_code=exit_code, valid=False)
        try:
            record = json.loads((args.output / name / "manifest.json").read_text())
            row.update(valid=not exit_code and record["valid"], metrics=record.get("metrics", {}),
                       error=record.get("error"), warnings=record.get("warnings", []))
        except (OSError, ValueError) as error:
            row["error"] = str(error)
        rows.append(row)
        (args.output / "summary.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
        if plan["batch"] in ("placement_height", "placement_sweep_smoke", "placement_grid", "placement_completion") and not row["valid"]:
            raise RuntimeError("Stop corrected-height smoke after invalid placement")
        if exit_code in (124, 134, -6, -11):
            raise RuntimeError("Fatal runtime failure; stopping batch")


if __name__ == "__main__":
    main()
