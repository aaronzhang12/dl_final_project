import argparse
import itertools
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np

from cloth_transfer.evaluation.rail import RailRuns
from cloth_transfer.models.rail_policy import make_policy, policy_input, video_features


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def demonstrations(plan, runs, source_bends):
    for bend, start, release in itertools.product(source_bends, plan["starts"], plan["reference_releases"]):
        key = (bend, start, release)
        if runs.outcome(key).on_rail:
            yield key, video_features(runs.paths[key])


def train(plan, runs, output, releases):
    inputs, costs = [], []
    references = demonstrations(plan, runs, plan["training_bends"])
    for source, video in references:
        bend, start, _ = source
        for target in plan["training_bends"]:
            if target != bend:
                inputs.append(policy_input(video, bend, target))
                costs.append([runs.outcome((target, start, action)).cost(runs.outcome(source))
                              for action in releases])
    models = {}
    stats = {"training_examples": len(inputs)}
    for name, materials in [("video", False), ("video_and_bend", True)]:
        model = make_policy(materials, plan["model_seed"])
        before = perf_counter()
        model.fit(np.array(inputs), np.array(costs))
        elapsed = perf_counter() - before
        network = model.steps[-1][1]
        stats[name] = {"training_seconds": elapsed, "iterations": network.n_iter_,
                       "network_parameters": sum(v.size for v in network.coefs_ + network.intercepts_)}
        joblib.dump(model, output / (name + ".joblib"))
        models[name] = model
    save_json(output / "training.json", stats)
    return models


def choose(plan, runs, models, targets, releases):
    decisions = []
    for source, video in demonstrations(plan, runs, [plan["reference_bend"]]):
        bend, start, release = source
        for target in targets:
            features = policy_input(video, bend, target)[None, :]
            choices = {"copy": release}
            for name, model in models.items():
                predicted_costs = model.predict(features)[0]
                choices[name] = releases[int(np.argmin(predicted_costs))]
            decisions.append({"source": list(source), "target_bend": target, "choices": choices})
    return decisions


def score(decisions, runs, references=None):
    if references is None:
        references = runs
    rows = []
    for decision in decisions:
        source = tuple(decision["source"])
        reference = references.outcome(source)
        for method, action in decision["choices"].items():
            key = (decision["target_bend"], source[1], action)
            outcome = runs.outcome(key)
            if method == "copy":
                source_log = json.loads((references.paths[source] / "manifest.json").read_text())
                target_log = json.loads((runs.paths[key] / "manifest.json").read_text())
                if source_log["commands"] != target_log["commands"]:
                    raise ValueError(f"Copied gripper commands differ for {source} and {key}")
            rows.append(dict(source=list(source), reference_share=reference.far_share,
                             target_bend=key[0], method=method, release=action,
                             far_share=outcome.far_share, on_rail=outcome.on_rail,
                             error_pp=100 * outcome.error(reference), replay=runs.paths[key].name))
    totals = {}
    for method in decisions[0]["choices"]:
        subset = [row for row in rows if row["method"] == method]
        totals[method] = {"mean_error_pp": float(np.mean([row["error_pp"] for row in subset])),
                          "missed_hangs": sum(not row["on_rail"] for row in subset), "tasks": len(subset)}
    return {"summary": totals, "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", type=Path)
    parser.add_argument("stage", choices=["train", "score-test"])
    args = parser.parse_args()
    experiment = args.experiment.resolve()
    record = json.loads((experiment / "provenance.json").read_text())
    output = experiment.parents[1] / record["output_directory"]
    plan = json.loads((experiment / "design.json").read_text())
    runs = RailRuns(output, plan.get("mode", "drape"))
    decisions_path = output / "test_choices.json"
    if args.stage == "train":
        if decisions_path.exists() or any(bend in plan["test_bends"] for bend, _, _ in runs.paths):
            raise ValueError("Test choices or executions already exist. Use a fresh experiment for retraining.")
        releases = plan["groups"][0]["releases"]
        models = train(plan, runs, output, releases)
        validation = choose(plan, runs, models, [plan["validation_bend"]], releases)
        save_json(output / "validation_scores.json", score(validation, runs))
        decisions = choose(plan, runs, models, plan["test_bends"], releases)
        save_json(decisions_path, decisions)
    else:
        decisions = json.loads(decisions_path.read_text())
        results = score(decisions, runs)
        save_json(output / "test_scores.json", results)
        print(json.dumps(results["summary"], indent=2))


if __name__ == "__main__":
    main()
