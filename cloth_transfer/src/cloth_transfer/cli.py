"""Lightweight project diagnostics and isolated experiment setup."""

import argparse
import importlib.util
import json
import platform
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


def project_root(explicit=None):
    if explicit is not None:
        candidates = [Path(explicit).resolve()]
    else:
        current = Path.cwd()
        candidates = [current, current / "cloth_transfer"]
    for candidate in candidates:
        if (candidate / "pyproject.toml").is_file() and (candidate / "configs").is_dir():
            return candidate
    raise ValueError("Run from the repository/project root or pass --project-root.")


def create_experiment(root, owner, name, config="configs/pilot.yaml"):
    for label, value in (("owner", owner), ("name", name)):
        if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", value):
            raise ValueError(f"{label} must contain lowercase letters, digits, and single hyphens.")
    root = Path(root)
    source = Path(config)
    if not source.is_absolute():
        source = root / source
    if not source.is_file():
        raise ValueError(f"Config does not exist: {source}")
    created = datetime.now(timezone.utc)
    experiment_id = f"{created:%Y%m%dT%H%M%S%fZ}-{owner}-{name}-{uuid4().hex[:8]}"
    destination = root / "experiments" / experiment_id
    destination.mkdir(parents=True, exist_ok=False)
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False
        )
        commit = revision.stdout.strip() if revision.returncode == 0 else None
    except FileNotFoundError:
        commit = None
    shutil.copyfile(source, destination / "config.yaml")
    metadata = {
        "experiment_id": experiment_id,
        "owner": owner,
        "created_at": created.isoformat(),
        "creation_commit": commit,
        "config_source": config,
        "output_directory": f"runs/{experiment_id}",
        "status": "planned",
    }
    (destination / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (destination / "README.md").write_text(
        f"# {name}\n\nOwner: {owner}\n\n"
        "## Hypothesis\n\nTODO\n\n## Execution\n\n"
        "Record actual Git SHA/dirty changes, environment, dataset/cache versions, seeds, "
        "and exact commands before running.\n\n"
        f"Outputs: `runs/{experiment_id}/` (ignored).\n\n"
        "## Results\n\nNot run. Label synthetic checks explicitly.\n\n"
        "## Interpretation and next steps\n\nTODO\n"
    )
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Report local capabilities without loading GPU libraries")
    preview = commands.add_parser("preview", help="Write a local geometry-only trajectory viewer")
    preview.add_argument("--project-root")
    preview.add_argument("--config", default="configs/sim_demo.json")
    preview.add_argument("--output", default="runs/trajectory-preview.html")
    experiment = commands.add_parser("new-experiment", help="Create an isolated experiment record")
    experiment.add_argument("--owner", required=True)
    experiment.add_argument("--name", required=True)
    experiment.add_argument("--config", default="configs/pilot.yaml")
    experiment.add_argument("--project-root")
    arguments = parser.parse_args(argv)
    if arguments.command == "doctor":
        print(json.dumps({
            "python": platform.python_version(),
            "platform": platform.platform(),
            "optional_modules_discoverable": {
                module: importlib.util.find_spec(module) is not None
                for module in ("numpy", "scipy", "yaml", "torch", "softgym", "pyflex")
            },
            "simulator_verified": False,
            "simulation_host_supported": platform.system() == "Linux" and platform.machine() == "x86_64",
            "nvidia_smi_available": shutil.which("nvidia-smi") is not None,
            "note": "Discovery only; GPU, rendering, and cluster compatibility are unverified.",
        }, indent=2))
        return 0
    if arguments.command == "preview":
        from cloth_transfer.analysis.viewers import write_preview
        from cloth_transfer.control.trajectory import sample_trajectory
        from cloth_transfer.sim.demo_config import validate_config

        try:
            root = project_root(arguments.project_root)
            settings = validate_config(json.loads((root / arguments.config).read_text()))
            width = (settings["cloth_size"][0] - 1) * 0.00625
            depth = (settings["cloth_size"][1] - 1) * 0.00625
            starts = [[-width / 2, 0.025, -depth / 2], [-width / 2, 0.025, depth / 2]]
            ends = [[width / 2, 0.025, -depth / 2], [width / 2, 0.025, depth / 2]]
            paths = sample_trajectory(starts, ends, settings["trajectory"])
            destination = root / arguments.output
            if destination.exists():
                raise ValueError("Output exists; choose a new --output path.")
            destination.parent.mkdir(parents=True, exist_ok=True)
            write_preview(destination, paths, settings, 0.01)
        except (ValueError, OSError, KeyError, TypeError) as error:
            parser.error(str(error))
        print(destination)
        return 0
    try:
        destination = create_experiment(
            project_root(arguments.project_root), arguments.owner, arguments.name, arguments.config
        )
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(destination)
    return 0
