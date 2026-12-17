"""Copy the Oscar inputs used by one partition of the 14-material throw study."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))
from cloth_transfer.data.throws import PRE_THROW, check_plan, iter_cells, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("partition", choices=("fit", "test"))
    args = parser.parse_args()
    plan = read(Path(__file__).with_name("study14.json"))
    check_plan(plan)
    splits = {"train", "validation"} if args.partition == "fit" else {"test"}
    files = []
    for *_, episode in iter_cells(Path("throws"), plan, splits):
        files.extend([episode / "manifest.json", episode / PRE_THROW])
    for material, spec in plan["materials"].items():
        if spec["split"] not in splits:
            continue
        pairs = plan["source_probe_pairs"] if spec["split"] == "train" else 1
        for pair in range(pairs):
            for kind in ("lift", "pull"):
                probe = Path("probes") / material / ("pair-%02d" % pair) / kind
                files.extend([probe / "manifest.json", probe / "model_frames.json", probe / "frames"])

    host = os.environ.get("OSCAR_HOST", "mgkorimi@ssh.ccv.brown.edu")
    source = f"{host}:scratch/cloth-transfer/throw-study14/"
    dest = PROJECT / "runs/throw-study14/data"
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "-rt", "--files-from=-", source, str(dest) + "/"],
                   input="".join(f"{path}\n" for path in files), text=True, check=True)
    print("Copied", args.partition, "inputs to", dest)


if __name__ == "__main__":
    main()
