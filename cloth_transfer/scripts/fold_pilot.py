"""One 16-fold repeat of the shared-trajectory pilot; Python 3.6 compatible."""

import argparse
import copy
import html
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cloth_transfer.control.trajectory import sample_trajectory
from cloth_transfer.sim.demo_config import validate_config


def pilot_configs(plan, base, repeat):
    if plan["purpose"] != "temporary_folding_calibration_not_train_or_test" or repeat not in range(plan["repeats"]):
        raise ValueError("Invalid calibration plan or repeat.")
    if len(plan["cases"]) != 4 or len(plan["trajectories"]) not in (4, 8) or plan["repeats"] != 2:
        raise ValueError("Pilot is bounded to 4 materials x 4 or 8 shared trajectories x 2 repeats.")
    rows = []
    for case in plan["cases"]:
        for trajectory in plan["trajectories"]:
            for name in (case["name"], trajectory["name"]):
                if not name or any(character not in "abcdefghijklmnopqrstuvwxyz_" for character in name):
                    raise ValueError("Unsafe pilot identifier.")
            settings = copy.deepcopy(base)
            settings.update(zip(("stretch_stiffness", "bend_stiffness", "shear_stiffness"), case["stiffness"]))
            if settings["shear_stiffness"] != 0.9:
                raise ValueError("Shear is fixed for this pilot.")
            settings["seed"] = repeat
            settings["purpose"] = plan["purpose"]
            settings["trajectory"] = {key: value for key, value in trajectory.items() if key != "name"}
            validate_config(settings)
            path = sample_trajectory([[0, 0.025, 0], [0, 0.025, .2]], [[.3, .025, 0], [.3, .025, .2]], settings["trajectory"])
            if any(abs(after[picker][axis] - before[picker][axis]) > 0.01
                   for before, after in zip(path, path[1:]) for picker in range(2) for axis in range(3)):
                raise ValueError("Trajectory exceeds picker displacement limit.")
            rows.append((case["name"], trajectory["name"], settings))
    if len({(case, trajectory) for case, trajectory, settings in rows}) != 4 * len(plan["trajectories"]):
        raise ValueError("Duplicate pilot combination.")
    return rows


def ranking_summary(rows, expected_count=16):
    if len(rows) != expected_count or not all(row["valid"] for row in rows):
        return {"status": "incomplete", "note": "Do not compare rankings until all shared cells are valid."}
    materials = sorted({row["material"] for row in rows})
    trajectories = sorted({row["trajectory"] for row in rows})
    scores = {(row["material"], row["trajectory"]): row["quality"] for row in rows}
    best_global = max(trajectories, key=lambda trajectory: sum(scores[material, trajectory] for material in materials))
    return {"status": "complete", "best_mean_trajectory": best_global,
            "per_material": {material: {"ranked_trajectories": sorted(trajectories, key=lambda trajectory: scores[material, trajectory], reverse=True),
                                         "in_sample_oracle_gain_over_global": max(scores[material, trajectory] for trajectory in trajectories) - scores[material, best_global]}
                             for material in materials},
            "warning": "In-sample pilot oracle, not learned performance. Compare both repeats and inspect renders before declaring success or ranking changes."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=ROOT / "configs/fold_pilot.json")
    parser.add_argument("--repeat", type=int, choices=(0, 1), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    base = json.loads((ROOT / "configs" / plan["base_config"]).read_text())
    configs = pilot_configs(plan, base, args.repeat)
    if args.dry_run:
        print(json.dumps(configs, indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    rows = []
    for material, trajectory, settings in configs:
        episode_id = material + "-" + trajectory
        config_path = args.output / (episode_id + ".json")
        config_path.write_text(json.dumps(settings, indent=2))
        destination = args.output / episode_id
        print("Running " + episode_id, flush=True)
        with (args.output / (episode_id + ".log")).open("w") as log:
            try:
                result = subprocess.run(["bash", str(ROOT / "scripts/softgym.sh"), "demo", "--mode", "fold",
                                         "--config", str(config_path), "--output", str(destination)],
                                        stdout=log, stderr=subprocess.STDOUT, timeout=120)
                exit_code = result.returncode
            except subprocess.TimeoutExpired:
                exit_code = 124
        row = {"material": material, "trajectory": trajectory, "repeat": args.repeat,
               "exit_code": exit_code, "valid": False, "episode": episode_id}
        try:
            manifest = json.loads((destination / "manifest.json").read_text())
            if exit_code or not manifest["valid"] or not manifest.get("released"):
                raise ValueError(manifest.get("failure_reason", "Invalid fold; inspect episode log."))
            row.update(valid=True, **manifest["metrics"])
        except (OSError, ValueError, KeyError) as error:
            row["error"] = str(error)
        rows.append(row)
        (args.output / "summary.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
        if exit_code in (124, 134, -6, -11):
            break
    (args.output / "rankings.json").write_text(json.dumps(ranking_summary(rows, len(configs)), indent=2) + "\n")
    cards = ['<li><a href="{}/index.html">{}</a>: {}</li>'.format(html.escape(row["episode"]),
             html.escape(row["episode"]), html.escape(str(row.get("quality", row.get("error"))))) for row in rows]
    (args.output / "index.html").write_text('<!doctype html><meta charset="utf-8"><h1>Folding calibration, not test results</h1><p>Higher quality is better. Success thresholds not calibrated.</p><ul>' + "".join(cards) + "</ul>")
    if len(rows) != len(configs) or not all(row["valid"] for row in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
