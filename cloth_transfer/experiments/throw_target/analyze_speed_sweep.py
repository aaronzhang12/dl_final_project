"""Compare fixed and material-specific choices on each held-out starting offset."""
import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from cloth_transfer.data.throws import check_plan, iter_cells, outcome, read


def compare(plan, rows):
    materials = list(plan["materials"])
    starts = range(len(plan["initial_x_offsets"]))
    actions = plan["actions"]
    errors = {(r["material"], r["start"], r["action"]): r["center_error_widths"] for r in rows}
    expected = {(m, i, a) for m in materials for i in starts for a in actions}
    if set(errors) != expected or len(rows) != len(expected):
        raise ValueError("Comparison requires one measured outcome per planned cell.")
    comparisons = []
    for held in starts:
        def choose(group):
            def rank(action):
                score = mean(errors[m, i, action] for m in group for i in starts if i != held)
                return score, actions[action]
            return min(actions, key=rank)

        shared = choose(materials)
        for m in materials:
            specific = choose([m])
            common_error = errors[m, held, shared]
            chosen_error = errors[m, held, specific]
            comparisons.append(dict(held_start=held, start_offset=plan["initial_x_offsets"][held],
                                    material=m, shared=shared, specific=specific,
                                    shared_error_widths=common_error, specific_error_widths=chosen_error,
                                    gain_widths=common_error-chosen_error))
    return comparisons


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path, help="Downloaded Oscar dataset directory")
    p.add_argument("--plan", type=Path, default=HERE/"speed_sweep.json")
    a = p.parse_args()
    plan = read(a.plan)
    check_plan(plan)
    rows = []
    problems = []
    for m, i, dx, action, speed, folder in iter_cells(a.dataset/"throws", plan, {"pilot"}):
        try:
            row = outcome(folder, plan, m, action, speed, dx)
        except (OSError, ValueError, KeyError) as exc:
            problems.append(str(exc))
            continue
        rows.append(dict(material=m, start=i, start_offset=dx, **row))
    if rows:
        with (a.dataset/"episodes.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if problems:
        raise SystemExit("Incomplete sweep; retained measured rows.\n" + "\n".join(problems))
    folds = compare(plan, rows)
    for r in folds:
        print("{start_offset:+.2f} {material:10s} shared={shared} material-specific={specific} "
              "held-out gain={gain_widths:+.4f} widths".format(**r))
    gain = mean(r["gain_widths"] for r in folds)
    unsettled = [r for r in rows if not r["settled"]]
    report = dict(plan=plan, folds=folds, mean_gain_widths=gain, unsettled=unsettled)
    (a.dataset/"comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print("Mean gain: {:+.4f} cloth widths; {} of {} landings unsettled.".format(gain,len(unsettled),len(rows)))


if __name__ == "__main__":
    main()
