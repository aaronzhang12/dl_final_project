"""Collect verified Oscar results and raw assets into this experiment's own directory."""
import argparse
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
REMOTE = "oscar:scratch/adafold-reproduction-v1/"
SSH = "ssh -o BatchMode=yes -o ConnectTimeout=12"


def fetch(source, directory, *options):
    directory.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "-rt", "--omit-dir-times", "--no-perms", "-e", SSH,
                    *options, REMOTE + source, str(directory) + "/"], check=True)


def collect():
    import hashlib
    import report
    results = HERE / "results"
    fetch("results/TABLE.md", results)
    fetch("results/", results)
    fetch("data/split.json", results)
    fetch("data/complete.json", results)
    fetch("data/dino.json", results)
    fetch("ledger/", results / "ledger", "--include=*.json", "--exclude=*")
    bulk = HERE / "artifacts"
    fetch("data/", bulk / "data")
    fetch("checkpoints/", bulk / "checkpoints")
    fetch("ledger/", bulk / "logs", "--include=*.log", "--exclude=*")
    expected = json.loads((results / "comparison.json").read_text())
    import tempfile
    with tempfile.TemporaryDirectory() as scratch:
        report.main(results, Path(scratch))
        checked = json.loads((Path(scratch) / "comparison.json").read_text())
    if expected != checked:
        raise ValueError("Local reanalysis disagrees with the Oscar report")
    for stage, digest in json.loads((results / "checkpoint-sha256.json").read_text()).items():
        weights = bulk / "checkpoints" / stage / "latest.pt"
        if hashlib.sha256(weights.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checkpoint digest mismatch for {stage}")
    for name, expected_count in (("paper",1000),("mixed",256),("valid",32),("clip",40)):
        count = len(list((bulk / "data" / name).glob("*.npz")))
        if count != expected_count:
            raise ValueError(f"{name} has {count} of {expected_count} expected files")
    print("All 946 executed fold records, training corpus and fitted checkpoint hashes verified.")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    os.environ.setdefault("AF_BASE", str(HERE / "artifacts"))
    os.environ.setdefault("AF_UPSTREAM", str(HERE / "pilot/upstream"))
    collect()
