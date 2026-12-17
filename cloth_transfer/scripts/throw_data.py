"""Plan, summarize or index real throw episodes without importing PyFlex or PyTorch."""
import argparse
import csv
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from cloth_transfer.data.throws import (PRE_THROW, check_plan, digest, iter_cells, make_plan,
                                       outcome, probe_frames, read, save_new)


def prepare(args, plan):
    splits = {"pilot": {"pilot"}, "fit": {"train", "validation"}, "test": {"test"}}[args.partition]
    if (args.partition == "pilot") != (plan["mode"] == "pilot"):
        raise ValueError("Pilot and held-out partitions must remain separate.")
    rows, clips, fingerprints = [], [], {}
    overrides = dict(value.split("=", 1) for value in args.probe_pair)
    selected = {mat for mat, spec in plan["materials"].items() if spec["split"] in splits}
    if set(overrides) - selected:
        raise ValueError("Probe override for unknown material in this partition.")
    use_probes = bool(args.probes or overrides)
    for mat in sorted(selected):
        spec = plan["materials"][mat]
        if use_probes:
            count = plan["source_probe_pairs"] if spec["split"] == "train" else 1
            if mat in overrides:
                if count != 1:
                    raise ValueError("Single-pair override would change train clip budget.")
                pairs = [Path(overrides[mat])]
            elif args.probes:
                pairs = [args.probes / mat / ("pair-%02d" % i) for i in range(count)]
            else:
                raise ValueError("Missing probe pair for " + mat)
            for i, pair in enumerate(pairs):
                for kind in ("lift", "pull"):
                    paths, signature = probe_frames(pair / kind, kind, spec["stiffness"])
                    if fingerprints.setdefault(kind, signature) != signature:
                        raise ValueError("Different commands/timing within probe type.")
                    clips.append(dict(material=mat, split=spec["split"], pair=i, kind=kind,
                                      paths=list(map(str, paths))))
    for mat, start, dx, action, speed, folder in iter_cells(args.throws, plan, splits):
        row = outcome(folder, plan, mat, action, speed, dx)
        # All candidates get one common pre-action observation from the drop trial.
        image = folder.parent / "drop" / PRE_THROW
        rows.append(dict(row, material=mat, split=plan["materials"][mat]["split"],
                         start=start, image=str(image.resolve()), episode=str(folder.resolve())))
    data = dict(version=1, plan=plan, plan_hash=digest(plan), partition=args.partition,
                rows=rows, clips=clips, probe_protocol=digest(fingerprints) if use_probes else None)
    save_new(args.output, data)
    print("Indexed %d throws, %d clips -> %s" % (len(rows), len(clips), args.output))


def summarize(args, plan):
    writer = csv.writer(sys.stdout)
    writer.writerow(["material", "start", "action", "speed", "status", "settled", "signed_offset",
                     "center_error_widths", "particle_error_widths", "airborne_dx"])
    for mat, start, dx, action, speed, folder in iter_cells(args.throws, plan, {"pilot", "train", "validation", "test"}):
        manifest = folder / "manifest.json"
        status = read(manifest)["status"] if manifest.exists() else "missing"
        if status != "completed":
            writer.writerow([mat, start, action, speed, status])
            continue
        r = outcome(folder, plan, mat, action, speed, dx)
        writer.writerow([mat, start, action, speed, status, r["settled"], r["offset"],
                         r["center_error_widths"], r["particle_error_widths"], r["flight_dx"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("mode", choices=("pilot", "study"))
    plan.add_argument("output", type=Path)
    summary = sub.add_parser("summarize")
    index = sub.add_parser("prepare")
    for p in (summary, index):
        p.add_argument("--plan", required=True, type=Path)
        p.add_argument("--throws", required=True, type=Path)
    index.add_argument("--output", type=Path, required=True)
    index.add_argument("--partition", choices=("pilot", "fit", "test"), required=True)
    index.add_argument("--probes", type=Path)
    index.add_argument("--probe-pair", action="append", default=[], metavar="MATERIAL=DIRECTORY")
    args = parser.parse_args()
    if args.command == "plan":
        data = make_plan(args.mode == "pilot")
        check_plan(data)
        save_new(args.output, data)
    else:
        data = read(args.plan)
        check_plan(data)
        (summarize if args.command == "summarize" else prepare)(args, data)


if __name__ == "__main__":
    main()
