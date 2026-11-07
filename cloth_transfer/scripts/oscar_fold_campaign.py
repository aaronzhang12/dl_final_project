"""Bounded two-allocation folding pilot, using the shared submission safeguards."""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cloth_transfer import orchestration as operations
from cloth_transfer.analysis.fold_review import write_review
from fold_pilot import pilot_configs

PLAN = "cloth_transfer/configs/fold_pilot.json"


def reserve(ledger, repeat):
    entries = ledger["batches"]
    if repeat not in (0, 1) or len(entries) >= 2 or any(entry["repeat"] == repeat for entry in entries):
        raise ValueError("Two jobs/32 folds total; no duplicate or automatic retries.")
    if repeat != len(entries) or (entries and entries[-1]["state"] != "COLLECTED"):
        raise ValueError("Run repeat 0 first and collect valid results before repeat 1.")
    entry = {"token": "cloth-f-{}-{}".format(ledger["id"], repeat), "kind": "fold", "repeat": repeat,
             "commit": ledger["approved_code"], "plan_path": PLAN, "plan_hash": operations.digest(ledger["plan"]),
             "episodes": 16, "reserved_gpu_minutes": 10, "memory_gib": 32,
             "created_at": operations.timestamp(), "state": "SUBMISSION_UNKNOWN"}
    entries.append(entry)
    return entry


def audit(root, ledger, entry):
    if (root / "checkout.txt").read_text().strip() != entry["commit"] or (root / "working-tree.patch").read_text().strip():
        raise ValueError("Snapshot provenance mismatch.")
    lock = json.loads((ROOT / "containers/softgym.lock.json").read_text())
    if (root / "container.sha256").read_text().split()[0] != lock["verified_sif_sha256"]:
        raise ValueError("Container hash mismatch.")
    screen = root / "screen"
    if json.loads((screen / "plan.json").read_text()) != ledger["plan"]:
        raise ValueError("Plan mismatch.")
    rows = json.loads((screen / "summary.json").read_text())
    configs = pilot_configs(ledger["plan"], json.loads((ROOT / "configs/probe_visual.json").read_text()), entry["repeat"])
    expected = {(material, trajectory): config for material, trajectory, config in configs}
    if len(rows) != 16 or {(row["material"], row["trajectory"]) for row in rows} != set(expected):
        raise ValueError("Incomplete or duplicate fold cells.")
    for row in rows:
        if not row["valid"] or row["exit_code"] or row["repeat"] != entry["repeat"]:
            raise ValueError("Invalid fold; inspect episode logs.")
        episode = (screen / row["episode"]).resolve()
        if screen.resolve() not in episode.parents:
            raise ValueError("Unsafe episode path.")
        record = json.loads((episode / "manifest.json").read_text())
        config = expected[row["material"], row["trajectory"]]
        if record["settings"] != config or record["softgym_commit"] != lock["commit"]:
            raise ValueError("Episode physics or simulator source changed.")
        if not record["valid"] or not record["released"] or record["status"] != "completed" or record["mode"] != "fold":
            raise ValueError("Incomplete fold.")
        if record["grasped_particles"] != [0, config["cloth_size"][0] * (config["cloth_size"][1] - 1)]:
            raise ValueError("Wrong grasp indices.")
        if not all(0 <= error <= 1e-6 for error in record["reset_max_abs_errors"].values()):
            raise ValueError("Reset mismatch.")
        for frame in record["frames"]:
            path = (episode / frame["path"]).resolve()
            if episode not in path.parents or not path.is_file():
                raise ValueError("Missing or unsafe render.")


def collect(remote, directory, ledger, entry):
    root = directory / entry["token"]
    if not root.exists():
        stage = directory / (entry["token"] + ".partial")
        stage.mkdir(exist_ok=True)
        archive = stage / "download.tar.gz"
        remote.download(entry["job_id"], archive, prefix="fold-pilot")
        operations.safe_extract(archive, stage)
        (stage / ("fold-pilot-" + entry["job_id"])).rename(root)
    entry["slurm_state"] = entry["state"]
    try:
        if entry["slurm_state"] != "COMPLETED":
            raise ValueError("Slurm did not report COMPLETED.")
        audit(root, ledger, entry)
        entry["state"] = "COLLECTED"
    except (OSError, ValueError, KeyError, TypeError) as error:
        entry.update(state="REVIEW_REQUIRED", error=str(error))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("init", "submit", "resume", "status", "report"))
    parser.add_argument("--repeat", type=int, choices=(0, 1))
    parser.add_argument("--approved-by")
    args = parser.parse_args()
    directory = ROOT / "runs/campaigns/fold-pilot-v1"
    ledger_path = directory / "ledger.json"
    with operations.exclusive(ROOT / "runs/campaigns/.lock"):
        if args.operation == "init":
            if ledger_path.exists() or not args.approved_by or operations.git("status", "--porcelain"):
                parser.error("Require a fresh campaign, named human approval, and clean committed code.")
            plan = json.loads((operations.REPOSITORY / PLAN).read_text())
            pilot_configs(plan, json.loads((ROOT / "configs/probe_visual.json").read_text()), 0)
            ledger = {"id": "fold-pilot-v1", "approved_by": args.approved_by, "approved_code": operations.git("rev-parse", "HEAD"),
                      "host": "oscar-login009", "created_at": operations.timestamp(), "plan": plan, "batches": [],
                      "budget": {"jobs": 2, "episodes": 32, "minutes_per_job": 10, "gpus_per_job": 1, "memory_gib": 32}}
            directory.mkdir(parents=True, exist_ok=True)
            operations.atomic_json(ledger_path, ledger)
            write_review(directory, ledger)
            return
        ledger = json.loads(ledger_path.read_text())
        remote = operations.Remote(ledger["host"])
        try:
            if args.operation == "submit":
                if operations.git("rev-parse", "HEAD") != ledger["approved_code"]:
                    raise ValueError("Frozen pilot commit changed; do not silently change the experiment.")
                operations.preflight(ledger, remote)
                entry = reserve(ledger, args.repeat)
                operations.atomic_json(ledger_path, ledger)
                response = remote.run(operations.submission_script(ledger, entry))
                job = response.splitlines()[-1] if response else ""
                if not job.isdigit():
                    raise ValueError("Ambiguous submission; use resume, not a new submit.")
                entry.update(job_id=job, state="SUBMITTED")
                print("Submitted folding job " + job, flush=True)
            elif args.operation in ("resume", "status"):
                while True:
                    for entry in ledger["batches"]:
                        if entry["state"] in ("COLLECTED", "REVIEW_REQUIRED"):
                            continue
                        operations.poll(remote, entry)
                        if args.operation == "resume" and entry["state"] in operations.TERMINAL:
                            collect(remote, directory, ledger, entry)
                    operations.atomic_json(ledger_path, ledger)
                    write_review(directory, ledger)
                    print([(entry.get("job_id"), entry["state"]) for entry in ledger["batches"]], flush=True)
                    if args.operation == "status" or all(entry["state"] in ("COLLECTED", "REVIEW_REQUIRED", "SUBMISSION_UNKNOWN") for entry in ledger["batches"]):
                        break
                    time.sleep(60)
        except Exception as error:
            ledger["last_error"] = {"at": operations.timestamp(), "message": str(error)}
            raise
        finally:
            operations.atomic_json(ledger_path, ledger)
            write_review(directory, ledger)


if __name__ == "__main__":
    main()
