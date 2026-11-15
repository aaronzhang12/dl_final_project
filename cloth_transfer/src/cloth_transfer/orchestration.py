"""Bounded local orchestration; Slurm remains authoritative for remote execution."""

import argparse
import contextlib
import fcntl
import hashlib
import html
import json
import os
import re
import shlex
import subprocess
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

PROJECT = Path(__file__).resolve().parents[2]
REPOSITORY = PROJECT.parent
FIRST_PLAN = "cloth_transfer/configs/material_screen_v2.json"
TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "BOOT_FAIL", "PREEMPTED", "DEADLINE", "REVOKED"}
INFRASTRUCTURE = {"NODE_FAIL", "BOOT_FAIL", "PREEMPTED"}
FINISHED = TERMINAL | {"COLLECTED", "REVIEW_REQUIRED"}


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


@contextlib.contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another campaign operation holds the local lock.")
        yield


def git(*arguments):
    return subprocess.check_output(["git", "-C", str(REPOSITORY), *arguments], text=True).strip()


def validate_plan(plan):
    if plan.get("schema_version") != 1 or plan.get("purpose") != "temporary_probe_calibration_not_train_or_test":
        raise ValueError("Only versioned calibration plans are permitted.")
    if plan.get("base_config") != "probe_visual.json" or plan.get("observation_seconds") != 1.8:
        raise ValueError("Base configuration and 1.8-second observation window are locked.")
    if set(plan) != {"schema_version", "purpose", "base_config", "observation_seconds", "cases"}:
        raise ValueError("Unknown plan fields are not authorized.")
    cases = plan["cases"]
    if not 3 <= len(cases) <= 8:
        raise ValueError("Require baseline, repeat, and at most six new cases.")
    names = set()
    for case in cases:
        if set(case) != {"name", "stiffness"} or not re.fullmatch(r"[a-z][a-z0-9_]{0,40}", case["name"]):
            raise ValueError("Invalid case fields or name.")
        if case["name"] in names:
            raise ValueError("Duplicate case name.")
        names.add(case["name"])
        values = case["stiffness"]
        if len(values) != 3 or any(type(value) not in (int, float) or not lower <= value <= 1
                                    for value, lower in zip(values, (0.1, 0.01, 0.1))):
            raise ValueError("Stiffness outside approved bounds.")
    if cases[0] != {"name": "baseline", "stiffness": [0.8, 1.0, 0.9]} or cases[-1] != {
            "name": "baseline_repeat", "stiffness": [0.8, 1.0, 0.9]}:
        raise ValueError("Exact baseline and final repeat controls are required.")
    if len({tuple(case["stiffness"]) for case in cases[:-1]}) != len(cases) - 1:
        raise ValueError("Only the final baseline repeat may duplicate a material.")
    return len(cases) * 2


def reserve(ledger, plan, revision, plan_path, rationale, retry_of=None):
    episodes = validate_plan(plan)
    entries = ledger["batches"]
    if len(entries) >= 3 or sum(entry["episodes"] for entry in entries) + episodes > 48:
        raise ValueError("Campaign budget exhausted (3 allocations / 30 GPU-min / 48 episodes).")
    if not rationale.strip():
        raise ValueError("A scientific rationale or infrastructure retry reason is required.")
    if entries:
        previous = entries[-1]
        if retry_of:
            repair = ledger.get("repair_approval", {})
            approved_repair = (repair.get("retry_of") == retry_of and repair.get("commit") == revision
                               and previous.get("slurm_state", previous["state"]) == "FAILED")
            if retry_of != previous["token"] or (previous.get("slurm_state", previous["state"]) not in INFRASTRUCTURE and not approved_repair):
                raise ValueError("Retry requires the last job's confirmed infrastructure failure.")
            if any(entry.get("retry_of") for entry in entries):
                raise ValueError("Only one infrastructure retry per campaign is allowed.")
            if previous["plan_hash"] != digest(plan) or (previous["commit"] != revision and not approved_repair):
                raise ValueError("Infrastructure retry must use the same code and plan.")
        elif previous.get("review", {}).get("decision") != "continue" or previous["state"] != "COLLECTED":
            raise ValueError("Previous batch requires collection and a positive evidence review.")
    elif retry_of:
        raise ValueError("No previous batch to retry.")
    if not entries and plan_path != FIRST_PLAN:
        raise ValueError("The first batch must be the already-approved second calibration plan.")
    if not retry_of and any(entry["plan_hash"] == digest(plan) for entry in entries):
        raise ValueError("This plan is already reserved; resume rather than resubmit.")
    entry = {"token": "cloth-c-{}-{}".format(ledger["id"], len(entries) + 1),
             "commit": revision, "plan_path": plan_path, "plan": plan, "plan_hash": digest(plan),
             "episodes": episodes, "reserved_gpu_minutes": 10, "rationale": rationale,
             "retry_of": retry_of, "created_at": timestamp(), "state": "SUBMISSION_UNKNOWN"}
    entries.append(entry)
    return entry


def approve_repair(ledger, revision, approved_by, rationale):
    if not approved_by or not rationale.strip() or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Repair approval requires a human approver, rationale, and full commit SHA.")
    entries = ledger["batches"]
    if not entries or entries[-1].get("slurm_state", entries[-1]["state"]) != "FAILED":
        raise ValueError("Repair requires a confirmed failed job.")
    if ledger.get("repair_approval") or any(entry.get("retry_of") for entry in entries):
        raise ValueError("The campaign's single repair/retry has already been authorized or used.")
    allowed = {"cloth_transfer/scripts/softgym.sh", "cloth_transfer/scripts/oscar_runtime.sh",
               "cloth_transfer/scripts/sim_demo.py", "cloth_transfer/scripts/oscar_material_screen.sbatch",
               "cloth_transfer/src/cloth_transfer/orchestration.py", "AGENTS.md"}
    changed = git("diff", "--name-only", ledger["approved_code"], revision).splitlines()
    if any(path not in allowed and not path.startswith(("cloth_transfer/tests/", "cloth_transfer/docs/", "cloth_transfer/results/"))
           for path in changed):
        raise ValueError("Repair may not change simulation physics, protocol, or material plans.")
    ledger["repair_approval"] = {"approved_by": approved_by, "rationale": rationale, "at": timestamp(),
                                 "previous_code": ledger["approved_code"], "commit": revision,
                                 "retry_of": entries[-1]["token"], "changed_files": changed}
    ledger["approved_code"] = revision


class Remote:
    def __init__(self, host):
        if not re.fullmatch(r"[A-Za-z0-9_@.-]+", host) or host.startswith("-"):
            raise ValueError("Invalid SSH host alias.")
        self.host = host

    def command(self):
        return ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=10",
                "-o", "ServerAliveCountMax=2", self.host, "bash", "-s"]

    def run(self, script, timeout=120):
        result = subprocess.run(self.command(), input="set -euo pipefail\n" + script,
                                capture_output=True, text=True, timeout=timeout)
        if result.returncode:
            raise RuntimeError("Remote operation failed: " + result.stderr[-2000:])
        return result.stdout.strip()

    def download(self, job_id, destination, prefix="material-screen"):
        if not re.fullmatch(r"\d+", job_id):
            raise ValueError("Invalid Slurm job ID.")
        if prefix not in ("material-screen", "fold-pilot", "task-screen", "learning"):
            raise ValueError("Unsupported artifact prefix.")
        command = 'set -e; tar -C "$HOME/scratch/cloth-transfer/runs" -czf - ' + prefix + '-' + job_id
        with destination.open("wb") as output:
            result = subprocess.run(self.command(), input=command.encode(), stdout=output,
                                    stderr=subprocess.PIPE, timeout=300)
        if result.returncode:
            raise RuntimeError("Artifact transfer failed: " + result.stderr.decode(errors="replace")[-1000:])


def remote_preamble(ledger):
    return 'repo="$HOME/projects/dl_final_project"\n'


def check_revision(ledger, revision, plan_path):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Use a full committed Git SHA.")
    if plan_path != FIRST_PLAN and not re.fullmatch(r"cloth_transfer/configs/calibration/[a-z0-9_-]+\.json", plan_path):
        raise ValueError("Adaptive plans must be in configs/calibration/.")
    changed = git("diff", "--name-only", ledger["approved_code"], revision).splitlines()
    if any(not path.startswith(("cloth_transfer/configs/calibration/", "cloth_transfer/results/")) for path in changed):
        raise ValueError("Code, protocol, or other locked files changed since campaign approval.")
    return json.loads(git("show", revision + ":" + plan_path))


def parallel_job_names(ledger):
    if ledger.get("id") != "task-screen-v1" or not ledger.get("parallel_after_smoke"):
        return set()
    return {entry["token"] for entry in ledger["batches"]
            if entry.get("kind") == "task_screen" and str(entry.get("job_id", "")).isdigit()}


def preflight(ledger, remote):
    if git("status", "--porcelain"):
        raise ValueError("Local checkout is dirty; commit reviewed changes first.")
    output = remote.run(remote_preamble(ledger) + '''
test -d "$repo/.git"
test -z "$(git -C "$repo" status --porcelain)"
GIT_TERMINAL_PROMPT=0 git -C "$repo" -c credential.helper='cache --timeout=3600' ls-remote origin HEAD
command -v sbatch
command -v apptainer
test -x "$HOME/envs/cloth-transfer-sim/bin/python"
test -f "$HOME/scratch/cloth-transfer/containers/softgym-candidate.sif"
hostname
squeue -h -u "$USER" -o '%j|%i|%T'
''')
    allowed = parallel_job_names(ledger)
    if any(line.startswith("cloth-") and line.split("|")[0] not in allowed for line in output.splitlines()):
        raise ValueError("Another cloth job is pending/running; wait before submitting.")
    return output


def submission_script(ledger, entry):
    script_name = "oscar_material_screen.sbatch"
    extra_environment = ""
    walltime = "00:10:00"
    queue_guard = '''if squeue -h -u "$USER" -o '%j' | grep -q '^cloth-'; then
    echo "Another cloth job is pending/running; submission paused." >&2
    exit 4
fi
'''
    allowed = parallel_job_names(ledger)
    if entry.get("kind") == "task_screen" and allowed:
        queue_guard = '''while IFS= read -r active; do
    case "$active" in
        ''' + "|".join(shlex.quote(name) for name in sorted(allowed)) + ''') ;;
        cloth-*) echo "Unrelated cloth job is active; submission paused." >&2; exit 4 ;;
    esac
done < <(squeue -h -u "$USER" -o '%j')
'''
    if entry.get("kind") == "task_screen":
        minutes = 40 if ledger["id"] == "layfold-v2" else (10 if ledger["id"] == "placement-height-v1" or entry.get("batch") in ("placement_sweep_smoke", "placement_completion") else 20)
        if ledger["id"] == "layfold-v2" and (entry.get("batch") != "layfold_refine" or entry.get("episodes") != 64 or ledger["budget"]["jobs"] != 1):
            raise ValueError("Layfold refinement permits one fixed 64-episode allocation.")
        if entry.get("reserved_gpu_minutes") != minutes or entry.get("memory_gib") != 32:
            raise ValueError("Task screen resources must match the bounded plan.")
        script_name = "oscar_task_screen.sbatch"
        walltime = "00:{:02d}:00".format(minutes)
    if entry.get("kind") == "learning_comparison":
        if ledger["id"] != "learning-v1" or entry.get("stage") not in ("probes", "learning"):
            raise ValueError("Unknown learning approval")
        expected = 10 if entry["stage"] == "probes" else 20
        if entry.get("reserved_gpu_minutes") != expected or entry.get("memory_gib") != 32:
            raise ValueError("Learning resources differ from approved cap")
        script_name = "oscar_learning.sbatch"
        walltime = "00:{:02d}:00".format(expected)
        extra_environment = "export CLOTH_LEARNING_STAGE={}\n".format(entry["stage"])
        if entry["stage"] == "learning":
            if not re.fullmatch(r"\d+", entry.get("probe_job", "")):
                raise ValueError("Missing reviewed probe job")
            extra_environment += "export CLOTH_PROBE_JOB={}\n".format(entry["probe_job"])
    if entry.get("kind") == "fold":
        if entry["repeat"] not in (0, 1):
            raise ValueError("Only two approved folding repeats.")
        script_name = "oscar_fold_pilot.sbatch"
        extra_environment = "export CLOTH_FOLD_REPEAT={}\n".format(entry["repeat"])
    return remote_preamble(ledger) + '''
mkdir -p "$HOME/.cache/cloth-transfer" "$HOME/scratch/cloth-transfer/campaigns"
exec 9>"$HOME/.cache/cloth-transfer/submit.lock"
flock -n 9
token=''' + shlex.quote(entry["token"]) + '''
attempt="$HOME/scratch/cloth-transfer/campaigns/$token"
if ! mkdir "$attempt"; then
    if test -f "$attempt/job-id"; then cat "$attempt/job-id"; exit 0; fi
    echo "Existing submission intent without acknowledgement; reconcile, do not resubmit." >&2
    exit 3
fi
''' + queue_guard + '''
test -z "$(git -C "$repo" status --porcelain)"
GIT_TERMINAL_PROMPT=0 git -C "$repo" -c credential.helper='cache --timeout=3600' fetch origin
revision=''' + shlex.quote(entry["commit"]) + '''
git -C "$repo" cat-file -e "$revision^{commit}"
test -n "$(git -C "$repo" branch -r --contains "$revision")"
snapshot="$attempt/source"
git -C "$repo" worktree add --detach "$snapshot" "$revision"
mkdir -p "$snapshot/cloth_transfer/external"
ln -s "$repo/cloth_transfer/external/softgym" "$snapshot/cloth_transfer/external/softgym"
export CLOTH_PROJECT_ROOT="$snapshot/cloth_transfer"
''' + extra_environment + '''
job=$(sbatch --parsable --job-name="$token" --time=''' + walltime + ''' --gres=gpu:1 --mem=32G --cpus-per-task=4 \
    --output="$attempt/slurm-%j.log" "$CLOTH_PROJECT_ROOT/scripts/''' + script_name + '''" \
    "$snapshot/"''' + shlex.quote(entry["plan_path"]) + ''')
job="${job%%;*}"
[[ "$job" =~ ^[0-9]+$ ]]
printf '%s\n' "$job" > "$attempt/job-id.tmp"
mv "$attempt/job-id.tmp" "$attempt/job-id"
printf '%s\n' "$job"
'''


def reconcile(remote, entry):
    result = remote.run('''
token=''' + shlex.quote(entry["token"]) + '''
marker="$HOME/scratch/cloth-transfer/campaigns/$token/job-id"
if test -f "$marker"; then cat "$marker"; fi
squeue -h -u "$USER" -n "$token" -o '%i'
sacct -X -n -P -u "$USER" -S ''' + shlex.quote(entry["created_at"][:10]) + ''' --name="$token" --format=JobIDRaw
''')
    identifiers = {line.strip().rstrip("|") for line in result.splitlines()
                   if re.fullmatch(r"\d+\|?", line.strip())}
    if len(identifiers) > 1:
        raise ValueError("Multiple jobs match this intent; human reconciliation required.")
    if identifiers:
        entry.update(job_id=identifiers.pop(), state="SUBMITTED")


def poll(remote, entry):
    if "job_id" not in entry:
        reconcile(remote, entry)
        if "job_id" not in entry:
            return
    job_id = entry["job_id"]
    if not re.fullmatch(r"\d+", job_id):
        raise ValueError("Invalid job ID in ledger.")
    result = remote.run("squeue -h -u \"$USER\" -o '%i|%T'\n" +
                        "sacct -X -n -P -j " + job_id + " --format=JobIDRaw,State,ExitCode\n")
    live = None
    accounted = None
    for line in result.splitlines():
        fields = line.strip().split("|")
        if len(fields) >= 3 and fields[0] == job_id:
            accounted = fields[1].split()[0].rstrip("+")
            entry["exit_code"] = fields[2]
        elif len(fields) == 2 and fields[0] == job_id:
            live = fields[1]
    entry.update(state=live or accounted or "ACCOUNTING_PENDING", checked_at=timestamp())


def safe_extract(archive, destination):
    with tarfile.open(archive, "r:gz") as handle:
        members = handle.getmembers()
        for member in members:
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts or not (member.isfile() or member.isdir()):
                raise ValueError("Unsafe artifact archive entry.")
            resolved = (destination / member.name).resolve()
            if destination.resolve() not in resolved.parents and resolved != destination.resolve():
                raise ValueError("Artifact path escapes destination.")
        handle.extractall(destination, members=members)


def audit_artifacts(root, entry):
    errors = []
    lock = json.loads((PROJECT / "containers/softgym.lock.json").read_text())
    if (root / "container.sha256").read_text().split()[0] != lock["verified_sif_sha256"]:
        errors.append("Container hash differs from verified image.")
    if (root / "working-tree.patch").read_text().strip():
        errors.append("Run checkout was modified.")
    if (root / "checkout.txt").read_text().strip() != entry["commit"]:
        errors.append("Run commit differs from approved commit.")
    screen = root / "screen"
    if json.loads((screen / "plan.json").read_text()) != entry["plan"]:
        errors.append("Recorded plan differs from approved plan.")
    rows = json.loads((screen / "summary.json").read_text())
    expected = {(case["name"], probe) for case in entry["plan"]["cases"] for probe in ("lift", "pull")}
    if len(rows) != entry["episodes"] or {(row["case"], row["probe"]) for row in rows} != expected:
        errors.append("Episode set incomplete or duplicated.")
    hashes = {}
    binary_hash = None
    schedules = None
    for case, probe in sorted(expected):
        episode = screen / case / probe
        record = json.loads((episode / "manifest.json").read_text())
        source = record.get("source", {})
        current_binary = source.get("pyflex_binary_sha256", "")
        if source.get("commit") != lock["commit"] or not re.fullmatch(r"[0-9a-f]{64}", current_binary):
            errors.append("Simulator provenance missing or incorrect.")
        if binary_hash is not None and binary_hash != current_binary:
            errors.append("PyFlex binary changed across episodes.")
        binary_hash = current_binary
        base = json.loads((PROJECT / "configs/probe_visual.json").read_text())
        material = next(item for item in entry["plan"]["cases"] if item["name"] == case)
        base.update(zip(("stretch_stiffness", "bend_stiffness", "shear_stiffness"), material["stiffness"]))
        if record.get("settings") != base:
            errors.append("Material or fixed settings mismatch.")
        if not record.get("valid") or record.get("status") != "completed" or record.get("step_count") != 180:
            errors.append(case + "/" + probe + ": invalid episode")
        if record.get("model_input_policy") != "ordered_rgb_only_no_commands_or_metadata":
            errors.append("RGB-only policy missing.")
        if not record.get("released") or not record.get("render_state_checks_passed"):
            errors.append("Release or rendering-state check failed.")
        if record.get("grasped_particles") != record["protocol"]["expected_particles"]:
            errors.append("Grasp mismatch.")
        if not record.get("reset_max_abs_errors") or any(not 0 <= value <= 1e-6 for value in record["reset_max_abs_errors"].values()):
            errors.append("Reset mismatch.")
        command_hash = record.get("commands_sha256")
        commands = [{key: value for key, value in command.items() if key not in ("step", "time", "action")}
                    for command in record["commands"]]
        actual_hash = hashlib.sha256(json.dumps(commands, sort_keys=True).encode()).hexdigest()
        if len(commands) != 180 or actual_hash != command_hash:
            errors.append("Recorded commands do not match their fingerprint.")
        if not command_hash or (probe in hashes and command_hash != hashes[probe]):
            errors.append("Commands differ across materials.")
        hashes[probe] = command_hash
        for key, count in (("frames", 32), ("diagnostic_frames", 55), ("debug_frames", 55)):
            frames = record[key]
            times = [frame["time"] for frame in frames]
            if len(frames) != count or len(set(times)) != count or times != sorted(times) or times[0] != 0 or times[-1] != 1.8:
                errors.append("Capture schedule invalid: " + key)
            for frame in frames:
                path = Path(frame["path"])
                if path.is_absolute() or ".." in path.parts or not (episode / path).is_file():
                    errors.append("Missing or unsafe frame path.")
        current = [[frame["time"] for frame in record[key]] for key in ("frames", "diagnostic_frames")]
        if schedules is not None and schedules != current:
            errors.append("Capture times differ across materials.")
        schedules = current
        if json.loads((episode / "model_frames.json").read_text()) != {"rgb_frames": [frame["path"] for frame in record["frames"]]}:
            errors.append("Model allowlist contains unexpected data.")
    if any(not row.get("valid") or row.get("camera_clipped") is not False for row in rows):
        errors.append("Scientific failure or camera clipping requires review.")
    if not (screen / "index.html").is_file():
        errors.append("Missing gallery.")
    return sorted(set(errors))


def collect(remote, directory, entry):
    if entry["state"] in ("COLLECTED", "REVIEW_REQUIRED"):
        return
    poll(remote, entry)
    if entry["state"] not in TERMINAL:
        return
    destination = directory / entry["token"]
    if not destination.exists():
        staging = directory / (entry["token"] + ".partial")
        staging.mkdir(exist_ok=True)
        archive = staging / "download.tar.gz"
        remote.download(entry["job_id"], archive)
        safe_extract(archive, staging)
        (staging / ("material-screen-" + entry["job_id"])).rename(destination)
    entry.update(artifacts=destination.name, slurm_state=entry["state"])
    try:
        errors = audit_artifacts(destination, entry)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        errors = ["Incomplete or malformed artifacts: " + str(error)]
    if entry["slurm_state"] != "COMPLETED":
        errors.append("Slurm did not report COMPLETED.")
    entry.update(audit_errors=errors, state="REVIEW_REQUIRED" if errors else "COLLECTED")


def report(directory, ledger):
    cards = []
    for entry in ledger["batches"]:
        link = ""
        if entry.get("artifacts"):
            link = '<a href="{}/screen/index.html">Open synchronized gallery</a>'.format(html.escape(entry["artifacts"]))
        cards.append("<section><h2>{}</h2><p>{} · job {}</p><p>{}</p>{}<pre>{}</pre></section>".format(
            html.escape(entry["token"]), html.escape(entry["state"]), html.escape(entry.get("job_id", "unconfirmed")),
            html.escape(entry["rationale"]), link, html.escape(json.dumps(entry.get("review", entry.get("audit_errors", [])), indent=2))))
    page = '<!doctype html><meta charset="utf-8"><title>Oscar campaign</title><style>body{{font:16px system-ui;margin:32px;max-width:1000px}}section{{border-top:1px solid #ccc;padding:12px}}pre{{white-space:pre-wrap}}</style><h1>Bounded calibration campaign</h1><p>{}/3 allocations reserved; {}/48 episodes reserved. Monitoring requires an active local runner. Simulation completion is not scientific approval.</p>{}'.format(
        len(ledger["batches"]), sum(entry["episodes"] for entry in ledger["batches"]), "".join(cards))
    (directory / "index.html").write_text(page, encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("init", "preflight", "submit", "status", "collect", "report", "resume", "review", "approve-repair"))
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--host", default="oscar")
    parser.add_argument("--approved-by")
    parser.add_argument("--commit")
    parser.add_argument("--plan", default=FIRST_PLAN)
    parser.add_argument("--rationale", default="")
    parser.add_argument("--retry-of")
    parser.add_argument("--decision", choices=("continue", "stop"))
    parser.add_argument("--evidence", default="")
    parser.add_argument("--poll-seconds", type=int, default=60)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,23}", args.campaign):
        parser.error("Use a short lowercase campaign identifier.")
    if args.poll_seconds < 60:
        parser.error("Poll interval must be at least 60 seconds.")
    directory = PROJECT / "runs/campaigns" / args.campaign
    ledger_path = directory / "ledger.json"
    with exclusive(PROJECT / "runs/campaigns/.lock"):
        if args.operation == "init":
            if ledger_path.exists() or not args.approved_by:
                parser.error("Initialization requires a fresh ID and --approved-by naming the approving human.")
            if git("status", "--porcelain"):
                parser.error("Commit reviewed code before approving a campaign.")
            directory.mkdir(parents=True, exist_ok=True)
            ledger = {"schema_version": 1, "id": args.campaign, "host": args.host,
                      "approved_by": args.approved_by, "approved_code": git("rev-parse", "HEAD"),
                      "created_at": timestamp(), "batches": []}
            atomic_json(ledger_path, ledger)
            report(directory, ledger)
            print(ledger_path)
            return
        ledger = json.loads(ledger_path.read_text())
        remote = Remote(ledger["host"])
        try:
            if args.operation == "approve-repair":
                if git("status", "--porcelain"):
                    raise ValueError("Commit the reviewed repair before approval.")
                approve_repair(ledger, args.commit or git("rev-parse", "HEAD"), args.approved_by, args.rationale)
            elif args.operation == "preflight":
                print(preflight(ledger, remote))
            elif args.operation == "submit":
                revision = args.commit or git("rev-parse", "HEAD")
                plan = check_revision(ledger, revision, args.plan)
                preflight(ledger, remote)
                entry = reserve(ledger, plan, revision, args.plan, args.rationale, args.retry_of)
                atomic_json(ledger_path, ledger)
                response = remote.run(submission_script(ledger, entry))
                job_id = response.splitlines()[-1] if response else ""
                if not re.fullmatch(r"\d+", job_id):
                    raise ValueError("Submission acknowledgement unclear; use status, not submit.")
                entry.update(job_id=job_id, state="SUBMITTED")
                print("Submitted job " + job_id)
            elif args.operation in ("status", "resume"):
                while True:
                    for entry in ledger["batches"]:
                        if entry["state"] not in FINISHED:
                            poll(remote, entry)
                        if args.operation == "resume" and entry["state"] in TERMINAL:
                            collect(remote, directory, entry)
                    atomic_json(ledger_path, ledger)
                    report(directory, ledger)
                    print([(entry["token"], entry["state"]) for entry in ledger["batches"]], flush=True)
                    if args.operation == "status" or not any(entry["state"] not in FINISHED | {"SUBMISSION_UNKNOWN"} for entry in ledger["batches"]):
                        break
                    time.sleep(args.poll_seconds)
            elif args.operation == "collect":
                for entry in ledger["batches"]:
                    collect(remote, directory, entry)
            elif args.operation == "review":
                if not ledger["batches"] or not args.decision or not args.evidence.strip():
                    raise ValueError("Review needs a batch, --decision, and actual visual/metric --evidence.")
                entry = ledger["batches"][-1]
                if entry["state"] != "COLLECTED":
                    raise ValueError("Cannot approve continuation after a validity or collection failure.")
                entry["review"] = {"decision": args.decision, "evidence": args.evidence, "at": timestamp()}
        except (RuntimeError, ValueError, subprocess.SubprocessError) as error:
            ledger["last_access_error"] = {"at": timestamp(), "message": str(error)}
            raise
        finally:
            atomic_json(ledger_path, ledger)
            report(directory, ledger)


if __name__ == "__main__":
    main()
