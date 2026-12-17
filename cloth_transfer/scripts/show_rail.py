"""Print the settled outcome of every completed run in an experiment as a markdown table.

Runs that saved the cloth at the moment of release also show the outcome measure at that
moment and how far the cloth was stretched along the carry direction (1.00 is unstretched).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cloth_transfer.evaluation.rail import RailRuns


def at_release(folder, measure):
    settings = json.loads((folder / "manifest.json").read_text())["settings"]
    with np.load(folder / "geometry.npz") as mesh:
        if "at_release" not in mesh:
            return "", ""
        particles = mesh["at_release"]
    columns, rows = settings["cloth_size"]
    spacing = np.linalg.norm(np.diff(particles.reshape(rows, columns, 3), axis=1), axis=2)
    return "{:.2%}".format(measure(particles, settings).far_share), "{:.2f}".format(spacing.mean() / 0.00625)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()
    experiment = args.experiment.resolve()
    project = experiment.parents[1]
    plan = json.loads((experiment / "design.json").read_text())
    if "pilot" in plan:
        plan = json.loads((project / "experiments" / plan["pilot"] / "design.json").read_text())
    output = project / json.loads((experiment / "provenance.json").read_text())["output_directory"]
    runs = RailRuns(output, plan.get("mode", "drape"))
    print("| Bend stiffness | Start | Release | Share at release | Stretch at release | Share settled | Stayed on | Replay |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |")
    for key in sorted(runs.paths):
        outcome = runs.outcome(key)
        share, stretch = at_release(runs.paths[key], runs.measure)
        print("| {} | {:+.3f} | {:.3f} | {} | {} | {:.2%} | {} | {} |".format(
            *key, share, stretch, outcome.far_share, "yes" if outcome.on_rail else "no", runs.paths[key].name))


if __name__ == "__main__":
    main()
