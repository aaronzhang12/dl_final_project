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
    "towel-pickup": ("gpu", 4, 24, 45, 2),
    "towel-setup": ("batch", 4, 16, 15, 3),
    "towel-smoke": ("gpu", 4, 24, 15, 2),
    "towel-training": ("gpu", 4, 24, 120, 2),
    "towel-development": ("gpu", 4, 24, 180, 2),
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
    "report": ("batch", 1, 4, 10, 2),
    "publish": ("batch", 1, 4, 10, 2),
    "fb-bank": ("batch", 32, 40, 60, 2),
    "fb-compare": ("batch", 16, 40, 90, 2),
    "fb-summary": ("batch", 2, 8, 10, 2),
    "fb-reference": ("batch", 32, 40, 30, 2),
    "fb-join": ("batch", 2, 8, 15, 2),
}

def output(*cmd):
    return subprocess.check_output(cmd, text=True).strip()

def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)

def already_completed(job):
    accounting = output("sacct","-X","-n","-P","-j",job,
                        "--format=JobIDRaw,State,ExitCode")
    records = [line.split("|") for line in accounting.splitlines() if line.strip()]
    if not records:
        return False
    return all(r[1].strip()=="COMPLETED" and r[2].strip()=="0:0" for r in records)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--reason", help="Required for a repair or checkpoint continuation")
    parser.add_argument("--ack-rejection",action="store_true",help="Reconcile a known, explicit sbatch rejection")
    parser.add_argument("--slices",type=int,default=1,help="Serial epoch blocks or disjoint evaluation shards")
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
                if not (args.ack_rejection and args.reason):
                    raise RuntimeError("Unacknowledged intent. Reconcile the recorded name in Slurm.")
                name=last["name"]
                if (output("squeue","-h","-u",os.environ["USER"],"-n",name,"-o","%i")
                    or output("sacct","-nX","-u",os.environ["USER"],"--name",name,
                              "-S",time.strftime("%Y-%m-%d",time.localtime(last["unix_time"])),
                              "--format=JobIDRaw")):
                    raise RuntimeError("Matching job exists. Resume it.")
                last["verified_rejection"]=args.reason
                save(records[-1],last)
            if not args.reason:
                print(last["job"])
                return
            if "job" in last and output("squeue", "-h","-u",os.environ["USER"],"-n",last["name"],"-o","%T"):
                raise RuntimeError("Prior allocation is active")
        if args.stage == "towel-pickup" and records:
            if last.get("job") != "10233956" or (BASE / "towel-unfolding-v1/pickup-v1").exists():
                raise RuntimeError("Only the approved replacement for the zero-execution job is permitted")
        evaluation = args.stage in ("eval-paper", "eval-probe")
        if args.slices < 1 or (args.slices > 1 and not evaluation and args.stage not in ("paper","matched","probe")):
            raise ValueError("Only full training and evaluation support slices")
        used = sum(json.loads(p.read_text()).get("slices",1) for p in records
                   if not json.loads(p.read_text()).get("verified_rejection"))
        if used + args.slices > cap:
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
                    "probe": ["eval-paper"], "eval-probe": ["matched", "probe"],
                    "report": ["eval-probe"], "publish": ["report"], "fb-bank": ["collect"], "fb-compare": ["fb-bank"], "fb-summary": ["fb-compare"], "fb-reference": ["fb-bank"], "fb-join": ["fb-reference","fb-summary","eval-paper"]}
        required.update({"towel-smoke":["towel-setup"], "towel-training":["towel-smoke"],
                         "towel-development":["towel-training"]})
        required["towel-pickup"] = ["towel-training"]
        dependencies = []
        for stage in required.get(args.stage, []):
            prior = sorted(ledger.glob(stage + ".*.json"))
            if not prior:
                raise RuntimeError("Missing prerequisite: " + stage)
            prior_id=json.loads(prior[-1].read_text())["job"]
            if not already_completed(prior_id):
                dependencies.append(prior_id)
        if dependencies:
            cmd += ["--dependency", "afterok:" + ":".join(dependencies), "--kill-on-invalid-dep=yes"]
        if partition == "gpu":
            cmd += ["--gres=gpu:1"]
        if args.slices>1:
            if evaluation:
                cmd += ["--array", f"0-{args.slices-1}%2", "--export", f"ALL,AF_SHARDS={args.slices}"]
            else:
                cmd += ["--array", f"0-{args.slices-1}%1","--export",f"ALL,AF_SLICES={args.slices}"]
        cmd += [str(wrapper), args.stage]
        record = dict(name=name, commit=sha, authorization=("Aaron requested additional controller and RL comparisons" if args.stage.startswith("fb-") else "Aaron requested full AdaFold on Oscar"),
                      unix_time=time.time(), command=cmd, reason=args.reason, slices=args.slices)
        if args.stage.startswith("towel-"):
            record["authorization"] = "Aaron requested the 416-execution towel pilot after reviewing its design"
        if args.stage == "towel-pickup":
            record["authorization"] = "Aaron requested matched pickups at 75% swing, then a pickup-by-motion comparison. 128 attempts across the original allocation and the single approved replacement for missing simulator image in job 10233956."
        save(path, record)
        job = output(*cmd).split(";")[0]
        if not job.isdigit():
            raise RuntimeError("Ambiguous Slurm response: " + job)
        save(path, dict(record, job=job))
        print(job)

if __name__ == "__main__":
    main()
