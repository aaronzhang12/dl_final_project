import argparse
import json
from pathlib import Path

import joblib

from cloth_transfer.evaluation.fixed_release import fit_fixed_releases
from cloth_transfer.evaluation.rail import RailRuns
from learn_rail import choose, save_json, score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", type=Path)
    parser.add_argument("stage", choices=["freeze", "score"])
    args = parser.parse_args()
    experiment = args.experiment.resolve()
    project = experiment.parents[1]
    design = json.loads((experiment / "design.json").read_text())
    pilot = project / "experiments" / design["pilot"]
    plan = json.loads((pilot / "design.json").read_text())
    pilot_record = json.loads((pilot / "provenance.json").read_text())
    record = json.loads((experiment / "provenance.json").read_text())
    pilot_output = project / pilot_record["output_directory"]
    output = project / record["output_directory"]
    output.mkdir(parents=True, exist_ok=True)
    mode = plan.get("mode", "drape")
    pilot_runs = RailRuns(pilot_output, mode)
    frozen = output / "test_choices.json"

    if args.stage == "freeze":
        if frozen.exists() or any(output.glob("*/manifest.json")):
            raise ValueError("Freeze choices once, before collecting test outcomes")
        previous_bends = set(plan["training_bends"] + plan["test_bends"] + [plan["validation_bend"]])
        if previous_bends.intersection(design["test_bends"]):
            raise ValueError("Use fresh stiffness settings for the new comparison")
        fixed, training_scores = fit_fixed_releases(plan, pilot_runs)
        model = joblib.load(pilot_output / "video_and_bend.joblib")
        decisions = choose(plan, pilot_runs, {"video_and_bend": model}, design["test_bends"],
                           plan["groups"][0]["releases"])
        for row in decisions:
            goal = row["source"][2]
            row["choices"] = {"fixed": fixed[goal], "video_and_bend": row["choices"]["video_and_bend"]}
        save_json(output / "fixed_training_scores.json", training_scores)
        save_json(frozen, decisions)
        print("Fixed releases by source goal:", fixed)
    else:
        results = score(json.loads(frozen.read_text()), RailRuns(output, mode), references=pilot_runs)
        save_json(output / "test_scores.json", results)
        print(json.dumps(results["summary"], indent=2))


if __name__ == "__main__":
    main()
