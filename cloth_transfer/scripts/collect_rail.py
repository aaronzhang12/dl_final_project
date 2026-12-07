import argparse
import itertools
import json
import os
import subprocess
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text())


def condition(settings):
    return (settings["bend_stiffness"], settings["start_offset_x"], settings["release_offset_x"])


def conditions(plan, choices_path):
    if choices_path:
        choices = read_json(choices_path)
        return sorted({(row["target_bend"], row["source"][1], action)
                       for row in choices for action in row["choices"].values()})
    return [key for group in plan["groups"]
            for key in itertools.product(group["bends"], plan["starts"], group["releases"])]


def run_condition(launcher, project, output, environment, name, mode):
    command = [str(launcher), mode, "--config", "/output/" + name]
    for attempt in range(3):
        previous = set(output.glob("*/manifest.json"))
        result = subprocess.run(command, cwd=project, env=environment)
        if result.returncode == 0:
            return
        created = set(output.glob("*/manifest.json")) - previous
        if len(created) == 1 and attempt < 2:
            failed = read_json(created.pop())
            if failed.get("step_count") == 0 and "Canonical reset check failed" in failed.get("failure_reason", ""):
                print("Reset rejected before motion. Retrying " + name, flush=True)
                continue
        result.check_returncode()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--frozen-test", action="store_true")
    args = parser.parse_args()
    experiment = args.experiment.resolve()
    project = experiment.parents[1]
    output = project / read_json(experiment / "provenance.json")["output_directory"]
    output.mkdir(parents=True, exist_ok=True)
    base = read_json(experiment / "config.yaml")
    plan = read_json(experiment / "design.json")
    base.update(plan["recording"])
    # A follow-up comparison names its pilot and inherits that pilot's task.
    task_plan = read_json(project / "experiments" / plan["pilot"] / "design.json") if "pilot" in plan else plan
    mode = task_plan.get("mode", "drape")
    completed = set()
    for path in output.glob("*/manifest.json"):
        manifest = read_json(path)
        if manifest.get("mode") == mode and manifest.get("valid") and manifest.get("status") == "completed":
            settings = manifest["settings"]
            if all(settings[key] == value for key, value in base.items()
                   if key not in ("bend_stiffness", "start_offset_x", "release_offset_x")):
                completed.add(condition(settings))
    launcher = Path(os.environ.get("CLOTH_RAIL_LAUNCHER", Path.home() / ".local/share/cloth-rail-pilot/run-demo"))
    environment = dict(os.environ, CLOTH_EXPERIMENT_ID=output.name)
    choices_path = output / "test_choices.json" if args.frozen_test else None
    for bend, start, release in conditions(plan, choices_path):
        if (bend, start, release) in completed:
            continue
        settings = dict(base, bend_stiffness=bend, start_offset_x=start, release_offset_x=release)
        name = "bend_{}_start_{}_release_{}.json".format(bend, start, release)
        (output / name).write_text(json.dumps(settings, indent=2) + "\n")
        print(name, flush=True)
        run_condition(launcher, project, output, environment, name, mode)
        completed.add((bend, start, release))


if __name__ == "__main__":
    main()
