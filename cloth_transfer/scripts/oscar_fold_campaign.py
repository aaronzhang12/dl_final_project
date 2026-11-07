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
PLANS = {"fold-pilot-v1": PLAN, "fold-trajectory-v2": "cloth_transfer/configs/fold_trajectory_v2.json"}


def reserve(ledger, repeat):
    entries = ledger["batches"]
    approval = ledger.get("retry_approval", {})
    retry = bool(entries and approval.get("retry_of") == entries[-1]["token"]
                 and approval.get("commit") == ledger["approved_code"]
                 and entries[-1].get("slurm_state", entries[-1]["state"]) == "FAILED"
                 and repeat == entries[-1]["repeat"])
    if repeat not in (0, 1) or len(entries) >= 2 or (any(entry["repeat"] == repeat for entry in entries) and not retry):
        raise ValueError("Two jobs total; no duplicate or automatic retries.")
    if not retry and (repeat != len(entries) or (entries and entries[-1]["state"] != "COLLECTED")):
        raise ValueError("Run repeat 0 first and collect valid results before repeat 1.")
    entry = {"token": "cloth-f-{}-{}".format(ledger["id"], len(entries)), "kind": "fold", "repeat": repeat,
             "commit": ledger["approved_code"], "plan_path": PLANS[ledger["id"]], "plan_hash": operations.digest(ledger["plan"]),
             "episodes": 4 * len(ledger["plan"]["trajectories"]), "reserved_gpu_minutes": 10, "memory_gib": 32,
             "created_at": operations.timestamp(), "state": "SUBMISSION_UNKNOWN"}
    if retry:
        entry["retry_of"] = entries[-1]["token"]
    entries.append(entry)
    return entry


def approve_retry(ledger, approver):
    if not approver or len(ledger["batches"]) != 1 or ledger.get("retry_approval"):
        raise ValueError("A single explicit approval is required for the remaining allocation.")
    previous = ledger["batches"][-1]
    if previous.get("slurm_state", previous["state"]) != "FAILED":
        raise ValueError("Only a confirmed failure may be retried.")
    if operations.git("status", "--porcelain"):
        raise ValueError("Commit the reviewed repair before approval.")
    revision = operations.git("rev-parse", "HEAD")
    allowed = {"cloth_transfer/scripts/oscar_fold_pilot.sbatch", "cloth_transfer/scripts/oscar_fold_campaign.py", "AGENTS.md"}
    changed = operations.git("diff", "--name-only", ledger["approved_code"], revision).splitlines()
    if any(path not in allowed and not path.startswith(("cloth_transfer/tests/", "cloth_transfer/docs/", "cloth_transfer/results/")) for path in changed):
        raise ValueError("Retry repair cannot change simulation physics, plans, or scoring.")
    ledger["retry_approval"] = {"approved_by": approver, "at": operations.timestamp(), "retry_of": previous["token"],
                                "previous_code": ledger["approved_code"], "commit": revision,
                                "reason": "User approved the repaired grid using the remaining allocation; no budget expansion."}
    ledger["approved_code"] = revision
    previous.update(slurm_state="FAILED", state="REVIEW_REQUIRED", error="Launcher failed before producing artifacts; job log inspected.")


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
    if len(rows) != len(expected) or {(row["material"], row["trajectory"]) for row in rows} != set(expected):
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
    parser.add_argument("operation", choices=("init", "submit", "resume", "status", "report", "approve-retry"))
    parser.add_argument("--repeat", type=int, choices=(0, 1))
    parser.add_argument("--approved-by")
    parser.add_argument("--campaign", choices=tuple(PLANS), default="fold-pilot-v1")
    args = parser.parse_args()
    directory = ROOT / "runs/campaigns" / args.campaign
    ledger_path = directory / "ledger.json"
    with operations.exclusive(ROOT / "runs/campaigns/.lock"):
        if args.operation == "init":
            if ledger_path.exists() or not args.approved_by or operations.git("status", "--porcelain"):
                parser.error("Require a fresh campaign, named human approval, and clean committed code.")
            plan = json.loads((operations.REPOSITORY / PLANS[args.campaign]).read_text())
            pilot_configs(plan, json.loads((ROOT / "configs/probe_visual.json").read_text()), 0)
            ledger = {"id": args.campaign, "approved_by": args.approved_by, "approved_code": operations.git("rev-parse", "HEAD"),
                      "host": "oscar-login009", "created_at": operations.timestamp(), "plan": plan, "batches": [],
                      "budget": {"jobs": 2, "episodes": 8 * len(plan["trajectories"]), "minutes_per_job": 10, "gpus_per_job": 1, "memory_gib": 32}}
            directory.mkdir(parents=True, exist_ok=True)
            operations.atomic_json(ledger_path, ledger)
            write_review(directory, ledger)
            return
        ledger = json.loads(ledger_path.read_text())
        remote = operations.Remote(ledger["host"])
        try:
            if args.operation == "approve-retry":
                approve_retry(ledger, args.approved_by)
            elif args.operation == "submit":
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
