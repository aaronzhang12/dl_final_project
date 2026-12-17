"""Run one material shard inside Oscar's verified simulator (legacy Python 3.6)."""
import argparse
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from cloth_transfer.data.throws import (STIFFNESS, check_plan, digest, outcome, probe_frames,
                                       read, save_new, throw_dir)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--material", required=True)
    p.add_argument("--stage", choices=["throws", "probes", "both"], required=True)
    a = p.parse_args()
    plan = read(a.plan)
    check_plan(plan)
    mat = a.material
    spec = plan["materials"][mat]
    # Each process owns exactly one material. Independent shards can run concurrently.
    import fcntl
    lock_dir = a.output / "shards" / mat
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan_copy = lock_dir / "plan.json"
        if plan_copy.exists() and digest(read(plan_copy)) != digest(plan):
            raise ValueError("Output belongs to another plan.")
        if not plan_copy.exists():
            save_new(plan_copy, plan)
        if a.stage in ("probes", "both"):
            config = read(PROJECT / "configs/probe_visual.json")
            config.update(zip(STIFFNESS, spec["stiffness"]))
            config_path = lock_dir / "probe-settings.json"
            if not config_path.exists():
                save_new(config_path, config)
            pairs = plan["source_probe_pairs"] if spec["split"] == "train" else 1
            for i in range(pairs):
                for kind in ("lift", "pull"):
                    dest = a.output / "probes" / mat / ("pair-%02d" % i) / kind
                    if not dest.exists():
                        subprocess.run([sys.executable, str(PROJECT/"scripts/probe_smoke.py"), "--probe", kind,
                                        "--config", str(config_path), "--output", str(dest)], check=True)
                    probe_frames(dest, kind, spec["stiffness"])
        if a.stage in ("throws", "both"):
            for i, dx in enumerate(plan["initial_x_offsets"]):
                for action, speed in plan["actions"].items():
                    dest = throw_dir(a.output / "throws", plan, mat, i, action)
                    if not dest.exists():
                        subprocess.run([sys.executable, str(PROJECT/"scripts/throw_pilot.py"),
                                        "--plan", str(plan_copy), "--start", str(i), "--material", mat,
                                        "--action", action, "--output", str(dest)], check=True)
                    outcome(dest, plan, mat, action, speed, dx)


if __name__ == "__main__":
    main()
