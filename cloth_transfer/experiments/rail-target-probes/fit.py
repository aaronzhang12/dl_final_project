import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from collect import output, plan
from prepare import group_goals, manifest, read, stage_reference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dino-source", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    stage_reference()
    manifest()
    reference = output / "reference"
    lock = read(reference / "containers/learning.lock.json")
    cache = output / "cache"
    environment = dict(os.environ, PYTHONPATH=str(reference / "src"), PYTHONDONTWRITEBYTECODE="1")

    def run(script, *options, allow_gate_failure=False):
        command = [sys.executable, str(reference / "scripts" / script), *map(str, options), "--device", args.device]
        result = subprocess.run(command, env=environment, capture_output=True, text=True)
        if result.returncode and not (allow_gate_failure and "No noncollapsed checkpoint" in result.stderr):
            raise RuntimeError(result.stdout[-1000:] + result.stderr)
        return result

    cache_index = cache / "fold-index.json"
    if cache_index.exists():
        manifest_hash = hashlib.sha256((output / "manifest.json").read_bytes()).hexdigest()
        if read(cache_index)["manifest_sha256"] != manifest_hash:
            raise ValueError("The cached images belong to a different experiment manifest.")
    else:
        run("cache_comparison.py", "--manifest", output / "manifest.json", "--rgb-root", output,
            "--dino-repo", args.dino_source, "--checkpoint", args.weights, "--output", cache,
            "--checkpoint-sha256", lock["checkpoint_sha256"], "--dino-commit", lock["dino_commit"])
    group_goals()
    for seed in plan["model_seeds"]:
        directory = output / f"seed-{seed}"
        directory.mkdir(exist_ok=True)
        encoder = directory / "encoder"
        if not (directory / "encoder.log").exists():
            result = run("train_encoder.py", "--cache-index", cache / "probe-index.json",
                         "--seed", seed, "--output", encoder, allow_gate_failure=True)
            (directory / "encoder.log").write_text(result.stdout + result.stderr)
        methods = ["image_only", "pooled_video"]
        if (encoder / "encoder.pt").exists():
            methods.append("probe_gru")
        for method in methods:
            destination = directory / method
            if (destination / "completed.json").exists():
                continue
            options = ["--encoder", encoder / "encoder.pt"] if method == "probe_gru" else []
            run("train_predictor.py", "--cache-index", cache / "rail-index.json", "--method", method,
                "--seed", seed, "--output", destination, *options)
            (destination / "completed.json").write_text(json.dumps({"method": method, "seed": seed}))
            print(f"Finished {method}, seed {seed}", flush=True)


if __name__ == "__main__":
    main()
