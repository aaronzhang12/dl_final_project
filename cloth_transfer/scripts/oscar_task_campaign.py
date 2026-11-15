"""Explicitly bounded task exploration, isolated from previous campaigns."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cloth_transfer import orchestration as operations
from cloth_transfer.control.task_screen import batch_plan, settings_for
from cloth_transfer.analysis.task_review import write_task_review

CAMPAIGN = "task-screen-v1"
BATCHES = ("smoke", "smoke_camera", "screen_a", "screen_b", "repeat_a", "repeat_b")
LAYFOLD_BUDGETS = {"layfold-v1": (1, 24), "layfold-v2": (1, 64), "layfold-v3": (1, 32), "layfold-speed-v1": (1, 48), "layfold-timing-v1": (1, 48), "placement-height-v1": (1, 8), "placement-grid-v1": (2, 52)}


def reserve(ledger, batch):
    entries = ledger["batches"]
    if batch == "placement_completion":
        if (ledger['id'] != 'placement-grid-v1' or len(entries) != 2
                or not ledger.get('completion_approval') or entries[-1]['state'] != 'REVIEW_REQUIRED'):
            raise ValueError('Explicit failed-grid completion approval required')
    plan = {"batch": batch, "cases": batch_plan(batch)}
    if len(entries) >= ledger["budget"]["jobs"] or sum(entry["episodes"] for entry in entries) + len(plan["cases"]) > ledger["budget"].get("episodes", 300):
        raise ValueError("Task screen budget exhausted")
    if ledger["id"] == "layfold-v1" and (entries or batch != "layfold"):
        raise ValueError("Layfold approval is one allocation / 24 episodes, without retries")
    if any(entry["batch"] == batch for entry in entries):
        raise ValueError("Duplicate batch; resume rather than resubmit")
    if entries:
        smoke = next((entry for entry in entries if entry["batch"] == "smoke_camera"), entries[0])
        if smoke["state"] != "COLLECTED" or not smoke.get("reviewed"):
            raise ValueError("Collect and visually review smoke before queueing the grid")
        if any(entry["state"] in ("SUBMISSION_UNKNOWN", "REVIEW_REQUIRED") for entry in entries) and batch != "placement_completion":
            raise ValueError("Resolve unknown submissions or failures first")
        if batch != "placement_completion" and not ledger.get("parallel_after_smoke") and (entries[-1]["state"] != "COLLECTED" or not entries[-1].get("reviewed")):
            raise ValueError("Collect and visually review previous batch first")
    order = BATCHES if ledger.get("camera_revision") else tuple(name for name in BATCHES if name != "smoke_camera")
    if ledger["id"] == "layfold-v1":
        order = ("layfold",)
    elif ledger["id"] == "layfold-v2":
        order = ("layfold_refine",)
    elif ledger["id"] == "layfold-v3":
        order = ("suspended_fold",)
    elif ledger["id"] == "layfold-speed-v1":
        order = ("suspended_speed",)
    elif ledger["id"] == "layfold-timing-v1":
        order = ("suspended_timing",)
    elif ledger["id"] == "placement-height-v1":
        order = ("placement_height",)
    elif ledger["id"] == "placement-grid-v1":
        order = ("placement_sweep_smoke", "placement_grid", "placement_completion")
    if batch != order[len(entries)]:
        raise ValueError("Run the predefined batches in order")
    entry = {"token": "cloth-t-{}-{}".format(ledger["id"], len(entries)), "kind": "task_screen",
             "batch": batch, "commit": ledger["approved_code"], "plan": plan,
             "plan_path": "cloth_transfer/configs/task_screen/" + batch + ".json",
             "plan_hash": operations.digest(plan), "episodes": len(plan["cases"]),
             "reserved_gpu_minutes": 40 if ledger["id"] == "layfold-v2" else (10 if ledger["id"] == "placement-height-v1" or batch in ("placement_sweep_smoke", "placement_completion") else 20), "memory_gib": 32, "created_at": operations.timestamp(),
             "camera_position": settings_for({}, plan["cases"][0])["camera_position"],
             "state": "SUBMISSION_UNKNOWN"}
    entries.append(entry)
    return entry


def audit(root, entry):
    if (root / "checkout.txt").read_text().strip() != entry["commit"] or (root / "working-tree.patch").read_text().strip():
        raise ValueError("Snapshot provenance mismatch")
    lock = json.loads((ROOT / "containers/softgym.lock.json").read_text())
    if (root / "container.sha256").read_text().split()[0] != lock["verified_sif_sha256"]:
        raise ValueError("Container mismatch")
    screen = root / "screen"
    if json.loads((screen / "plan.json").read_text()) != entry["plan"]:
        raise ValueError("Plan mismatch")
    rows = json.loads((screen / "summary.json").read_text())
    expected = entry["plan"]["cases"]
    if len(rows) != len(expected):
        raise ValueError("Incomplete batch")
    base = json.loads((ROOT / "configs/probe_visual.json").read_text())
    for row, case in zip(rows, expected):
        if any(row[key] != case[key] for key in ("task", "variant", "material", "repeat")):
            raise ValueError("Cell mismatch")
        episode = (screen / row["episode"]).resolve()
        if screen.resolve() not in episode.parents:
            raise ValueError("Unsafe episode path")
        if not row["valid"]:
            if entry["batch"] in ("placement_height", "placement_sweep_smoke", "placement_grid", "placement_completion"):
                raise ValueError("Invalid placement smoke episode")
            continue
        record = json.loads((episode / "manifest.json").read_text())
        expected_settings = settings_for(base, case)
        expected_settings["camera_position"] = entry.get("camera_position", [0.0, 0.65, 0.65])
        if record["task_config"] != case or record["settings"] != expected_settings:
            raise ValueError("Configuration mismatch")
        if record["softgym_commit"] != lock["commit"] or not record["released"] or not record["valid"]:
            raise ValueError("Runtime provenance/release mismatch")
        if record["metrics"] != row["metrics"]:
            raise ValueError("Metric summary mismatch")
        if entry["batch"] in ("suspended_fold", "suspended_speed", "suspended_timing", "placement_height", "placement_sweep_smoke", "placement_grid", "placement_completion"):
            minimum = record["setup"].get("all_particles_min_height", 0)
            if not math.isfinite(minimum) or minimum <= .015:
                raise ValueError("Task-invalid suspended start: some cloth is too close to the table")
        if entry["batch"] in ("placement_height", "placement_sweep_smoke", "placement_grid", "placement_completion"):
            import numpy as np
            shared = screen / ("start-" + case["material"] + ("-r" + str(case["repeat"]) if case.get("placement_family") else "") + ".npz")
            import hashlib
            if hashlib.sha256(shared.read_bytes()).hexdigest() != record["setup"]["shared_start_sha256"]:
                raise ValueError("Shared start hash mismatch")
            saved = np.load(shared, allow_pickle=False)
            actual = np.load(episode / "geometry.npz", allow_pickle=False)
            if not np.array_equal(saved["positions"].reshape(-1,4)[:,:3], actual["task_initial"]):
                raise ValueError("Placement initial cloth differs from shared saved state")
            if any("actual_picker_after" not in c for c in record["commands"]):
                raise ValueError("Missing actual picker telemetry")
            if case.get("placement_family"):
                motion = [c for c in record["commands"] if c["phase"] == "motion"]
                if [c["targets"] for c in motion] != record["placement_planned_path"]:
                    raise ValueError("Placement command deviation")
                release = next(c for c in record["commands"] if c["phase"] == "release")
                if release["step"] != motion[-1]["step"]+1:
                    raise ValueError("Unexpected pause before release")
                if not np.allclose(release["actual_picker_before"],record["setup"]["target_picker_positions"],atol=1e-6):
                    raise ValueError("Incorrect actual release pose")
                if case["placement_family"] == "sweep" and not all(v[0] < -.1 for v in record["last_grasped_interval_velocity"]):
                    raise ValueError("Sweep did not carry forward velocity into release")
        if case["task"] == "laydown_fold":
            executed = [command for command in record["commands"] if command["phase"] in ("laydown", "fold_over")]
            if [(command["phase"], command["targets"]) for command in executed] != [tuple(item) for item in record["planned_path"]]:
                raise ValueError("Executed two-phase path differs from the precomputed plan")
            if not all(command["grip"] for command in executed) or len(record["phase_boundaries"]) != 2:
                raise ValueError("Laydown/fold must remain grasped and execute both phases")
            if any(grasp["expected"] != grasp["actual"] for grasp in record["grasps"]):
                raise ValueError("Incorrect corner grasp")
        for frame in record["frames"]:
            path = (episode / frame["path"]).resolve()
            if episode not in path.parents or not path.is_file():
                raise ValueError("Missing or unsafe frame")


def collect(remote, directory, entry):
    root = directory / "roots" / entry["token"]
    root.parent.mkdir(exist_ok=True)
    if not root.exists():
        stage = directory / (entry["token"] + ".partial")
        stage.mkdir(exist_ok=True)
        archive = stage / "download.tar.gz"
        remote.download(entry["job_id"], archive, prefix="task-screen")
        operations.safe_extract(archive, stage)
        (stage / ("task-screen-" + entry["job_id"])).rename(root)
    entry["slurm_state"] = entry["state"]
    try:
        if entry["slurm_state"] != "COMPLETED":
            raise ValueError("Allocation did not complete")
        audit(root, entry)
        entry["state"] = "COLLECTED"
    except (OSError, ValueError, KeyError) as error:
        entry.update(state="REVIEW_REQUIRED", error=str(error))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("init", "submit", "resume", "status", "review", "report", "revise-camera", "repair-local-submission", "approve-completion"))
    parser.add_argument("--batch", choices=BATCHES + ("layfold", "layfold_refine", "suspended_fold", "suspended_speed", "suspended_timing", "placement_height", "placement_sweep_smoke", "placement_grid", "placement_completion"))
    parser.add_argument("--campaign", choices=(CAMPAIGN,) + tuple(LAYFOLD_BUDGETS), default=CAMPAIGN)
    parser.add_argument("--approved-by")
    parser.add_argument("--evidence")
    parser.add_argument("--jobs", type=int, choices=(3, 6), default=6)
    args = parser.parse_args()
    directory = ROOT / "runs/campaigns" / args.campaign
    path = directory / "ledger.json"
    with operations.exclusive(ROOT / "runs/campaigns/.lock"):
        if args.operation == "init":
            if path.exists() or not args.approved_by or operations.git("status", "--porcelain"):
                raise ValueError("Fresh campaign, explicit human approval, clean committed code required")
            ledger = {"id": args.campaign, "approved_by": args.approved_by,
                      "approved_code": operations.git("rev-parse", "HEAD"), "host": "oscar-login009",
                      "batches": [], "parallel_after_smoke": args.campaign == CAMPAIGN,
                      "budget": {"jobs": LAYFOLD_BUDGETS.get(args.campaign, (args.jobs, 300))[0],
                                 "minutes_per_job": 40 if args.campaign == "layfold-v2" else (10 if args.campaign == "placement-height-v1" else 20), "episodes": LAYFOLD_BUDGETS.get(args.campaign, (args.jobs, 300))[1],
                                                 "gpus_per_job": 1, "memory_gib": 32}}
            directory.mkdir(parents=True, exist_ok=True)
            operations.atomic_json(path, ledger)
            return
        ledger = json.loads(path.read_text())
        remote = operations.Remote(ledger["host"])
        try:
            if args.operation == "approve-completion":
                if ledger['id'] != 'placement-grid-v1' or ledger.get('completion_approval') or not args.approved_by or not args.evidence or operations.git('status', '--porcelain'):
                    raise ValueError('One explicit committed completion approval required')
                if len(ledger['batches']) != 2 or ledger['batches'][1].get('job_id') != '9106967' or ledger['batches'][1]['state'] != 'REVIEW_REQUIRED':
                    raise ValueError('Not the known failed placement grid')
                rows = json.loads((directory/'roots/cloth-t-placement-grid-v1-1/screen/summary.json').read_text())
                expected = batch_plan('placement_grid')
                if len(rows) != 35 or not all(r['valid'] for r in rows[:34]) or rows[34]['valid']:
                    raise ValueError('Unexpected completed cells')
                for row, case in zip(rows, expected):
                    if any(row[k] != case[k] for k in ('task','material','variant','repeat')):
                        raise ValueError('Unexpected cell order')
                # Scientific execution code and all original settings must remain frozen.
                frozen = ['cloth_transfer/scripts/task_episode.py', 'cloth_transfer/src/cloth_transfer/control/placement.py', 'cloth_transfer/src/cloth_transfer/control/trajectory.py', 'cloth_transfer/src/cloth_transfer/sim', 'cloth_transfer/containers', 'cloth_transfer/configs/task_screen/placement_grid.json']
                if operations.git('diff', ledger['approved_code'], 'HEAD', '--', *frozen):
                    raise ValueError('Completion cannot alter scientific execution')
                ledger['completion_approval'] = dict(approved_by=args.approved_by, evidence=args.evidence,
                    old_commit=ledger['approved_code'], new_commit=operations.git('rev-parse','HEAD'),
                    old_budget=ledger['budget'].copy(), failed_job='9106967', at=operations.timestamp())
                ledger['approved_code'] = operations.git('rev-parse','HEAD')
                ledger['budget'].update(jobs=3, episodes=66)
            elif args.operation == "repair-local-submission":
                if ledger["id"] != "placement-height-v1" or len(ledger["batches"]) != 1 or ledger.get("local_submission_repair"):
                    raise ValueError("Only the known pre-Slurm placement resource-check failure may be repaired")
                entry = ledger["batches"][0]
                if entry["state"] != "SUBMISSION_UNKNOWN" or entry.get("job_id"):
                    raise ValueError("Not an unacknowledged local reservation")
                operations.reconcile(remote, entry)
                if entry.get("job_id"):
                    raise ValueError("Existing job found; resume it")
                remote.run('test ! -e "$HOME/scratch/cloth-transfer/campaigns/cloth-t-placement-height-v1-0"')
                new = operations.git("rev-parse", "HEAD")
                changed = operations.git("diff", "--name-only", ledger["approved_code"], new).splitlines()
                allowed = {"cloth_transfer/src/cloth_transfer/orchestration.py",
                           "cloth_transfer/scripts/oscar_task_campaign.py", "cloth_transfer/tests/test_placement_height.py",
                           "cloth_transfer/experiments/placement_v1/HEIGHT_SMOKE.md"}
                if set(changed) - allowed:
                    raise ValueError("Local submission repair cannot change episode code or plan")
                ledger["local_submission_repair"] = dict(old_commit=ledger["approved_code"], new_commit=new,
                    at=operations.timestamp(), reason="submission_script rejected 10min before Remote.run; no remote intent or job found", budget_unchanged=True)
                ledger["approved_code"] = new
                entry["commit"] = new
                operations.preflight(ledger, remote)
                script = operations.submission_script(ledger, entry)
                operations.atomic_json(path, ledger)
                response = remote.run(script)
                job = response.splitlines()[-1] if response else ""
                if not job.isdigit():
                    raise ValueError("Ambiguous submission; resume only")
                entry.update(job_id=job, state="SUBMITTED")
                print("Submitted task job " + job, flush=True)
            elif args.operation == "revise-camera":
                if ledger["id"] != CAMPAIGN or ledger.get("camera_revision") or len(ledger["batches"]) != 1 or not args.evidence:
                    raise ValueError("One documented camera correction after the first smoke only")
                previous = ledger["batches"][0]
                if previous["state"] != "COLLECTED" or not previous.get("reviewed") or operations.git("status", "--porcelain"):
                    raise ValueError("Review smoke and commit the camera-only repair first")
                old = ledger["approved_code"]
                new = operations.git("rev-parse", "HEAD")
                module = "cloth_transfer/src/cloth_transfer/control/task_screen.py"
                before = operations.git("show", old + ":" + module)
                after = operations.git("show", new + ":" + module)
                expected = before.replace('if batch == "smoke":', 'if batch in ("smoke", "smoke_camera"):').replace(
                    "camera_position=[0.0, 0.65, 0.65]", "camera_position=[0.0, 0.8, 0.65]")
                if after != expected:
                    raise ValueError("Camera correction must not change material/action settings")
                allowed = {module, "cloth_transfer/scripts/oscar_task_campaign.py",
                           "cloth_transfer/src/cloth_transfer/analysis/task_review.py",
                           "cloth_transfer/configs/task_screen/smoke_camera.json", "AGENTS.md"}
                changed = operations.git("diff", "--name-only", old, new).splitlines()
                if any(name not in allowed and not name.startswith(("cloth_transfer/tests/", "cloth_transfer/docs/")) for name in changed):
                    raise ValueError("Camera correction may not alter simulator, actions, or metrics")
                ledger["camera_revision"] = {"old_commit": old, "new_commit": new,
                    "evidence": args.evidence, "at": operations.timestamp(), "budget_unchanged": True}
                ledger["approved_code"] = new
            elif args.operation == "submit":
                if operations.git("rev-parse", "HEAD") != ledger["approved_code"]:
                    raise ValueError("Frozen execution commit changed")
                operations.preflight(ledger, remote)
                entry = reserve(ledger, args.batch)
                stored = json.loads((operations.REPOSITORY / entry["plan_path"]).read_text())
                if stored != entry["plan"]:
                    raise ValueError("Committed plan differs")
                operations.atomic_json(path, ledger)
                response = remote.run(operations.submission_script(ledger, entry))
                job = response.splitlines()[-1] if response else ""
                if not job.isdigit():
                    raise ValueError("Ambiguous submission; resume, never resubmit")
                entry.update(job_id=job, state="SUBMITTED")
                print("Submitted task job " + job, flush=True)
            elif args.operation == "review":
                if not args.evidence or not ledger["batches"] or ledger["batches"][-1]["state"] != "COLLECTED":
                    raise ValueError("Collect and inspect renders, then provide evidence")
                ledger["batches"][-1]["reviewed"] = {"at": operations.timestamp(), "evidence": args.evidence}
            elif args.operation in ("resume", "status"):
                while True:
                    for entry in ledger["batches"]:
                        if entry["state"] in ("COLLECTED", "REVIEW_REQUIRED"):
                            continue
                        operations.poll(remote, entry)
                        if args.operation == "resume" and entry["state"] in operations.TERMINAL:
                            collect(remote, directory, entry)
                    operations.atomic_json(path, ledger)
                    write_task_review(directory, ledger)
                    print([(entry.get("job_id"), entry["state"]) for entry in ledger["batches"]], flush=True)
                    if args.operation == "status" or all(entry["state"] in ("COLLECTED", "REVIEW_REQUIRED", "SUBMISSION_UNKNOWN") for entry in ledger["batches"]):
                        break
                    time.sleep(60)
        finally:
            operations.atomic_json(path, ledger)
            write_task_review(directory, ledger)


if __name__ == "__main__":
    main()
