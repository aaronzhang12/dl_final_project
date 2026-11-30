"""Submit a versioned stage on Oscar from a committed, detached worktree."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

BASE = Path.home() / "scratch" / "adafold-reproduction-v1"
# partition, CPUs, memory GiB, wall minutes, maximum allocations including repairs
STAGES = {
    "setup": ("batch", 8, 32, 90, 4),
    "collect": ("batch", 32, 96, 720, 3),
    "smoke": ("gpu", 4, 32, 30, 3),
    "verify": ("gpu", 4, 32, 30, 3),
    "fixed": ("batch", 8, 32, 90, 2),
    "rate": ("gpu", 4, 32, 10, 2),
    "paper": ("gpu", 4, 48, 720, 8),
    "eval-paper": ("gpu", 4, 48, 720, 4),
    "matched": ("gpu", 4, 48, 720, 4),
    "probe": ("gpu", 4, 48, 720, 4),
    "eval-probe": ("gpu", 4, 48, 720, 6),
}

def output(*cmd):
    return subprocess.check_output(cmd, text=True).strip()

def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--reason", help="Required for a repair or checkpoint continuation")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    root = folder.parent
    sha = output("git", "-C", str(root), "rev-parse", "HEAD")
    if output("git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Source snapshot modified")
    ledger = BASE / "ledger"
    ledger.mkdir(parents=True, exist_ok=True)
    partition, cpus, mem, minutes, cap = STAGES[args.stage]
    with (ledger / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        records = sorted(ledger.glob(args.stage + ".*.json"))
        if records:
            last = json.loads(records[-1].read_text())
            if "job" not in last:
                raise RuntimeError("Unacknowledged intent. Reconcile the recorded name in Slurm.")
            if not args.reason:
                print(last["job"])
                return
            if output("squeue", "-h", "-j", last["job"], "-o", "%T"):
                raise RuntimeError("Prior allocation is active")
        if len(records) >= cap:
            raise RuntimeError("Stage reservation limit reached")
        name = "af-" + args.stage + "-" + str(len(records) + 1)
        path = ledger / (args.stage + ".%02d.json" % (len(records) + 1))
        wrapper = folder / "job.sh"
        cmd = ["sbatch", "--parsable", "--job-name", name, "-p", partition,
               "--cpus-per-task", str(cpus), "--mem", f"{mem}G", "--time", str(minutes),
               "--output", str(ledger / (name + "-%j.log")), "--chdir", str(folder)]
        required = {"collect": ["setup"], "fixed": ["setup"], "rate": ["smoke"],
                    "smoke": ["setup"], "verify": ["smoke"],
                    "paper": ["collect", "verify"],
                    "eval-paper": ["paper"], "matched": ["eval-paper"],
                    "probe": ["eval-paper"], "eval-probe": ["matched", "probe"]}
        dependencies = []
        for stage in required.get(args.stage, []):
            prior = sorted(ledger.glob(stage + ".*.json"))
            if not prior:
                raise RuntimeError("Missing prerequisite: " + stage)
            dependencies.append(json.loads(prior[-1].read_text())["job"])
        if dependencies:
            cmd += ["--dependency", "afterok:" + ":".join(dependencies), "--kill-on-invalid-dep=yes"]
        if partition == "gpu":
            cmd += ["--gres=gpu:1"]
        cmd += [str(wrapper), args.stage]
        record = dict(name=name, commit=sha, authorization="Aaron requested full AdaFold on Oscar",
                      unix_time=time.time(), command=cmd, reason=args.reason)
        save(path, record)
        job = output(*cmd).split(";")[0]
        if not job.isdigit():
            raise RuntimeError("Ambiguous Slurm response: " + job)
        save(path, dict(record, job=job))
        print(job)

if __name__ == "__main__":
    main()
