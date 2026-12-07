import json
import os
import subprocess
from pathlib import Path


experiment = Path(__file__).resolve().parent
project = experiment.parents[1]
plan = json.loads((experiment / "design.json").read_text())
output = project / json.loads((experiment / "provenance.json").read_text())["output_directory"]


def execute(mode, name, settings, extra):
    config = output / "configs" / (name + ".json")
    config.write_text(json.dumps(settings, indent=2))
    runtime = Path(os.environ["RAIL_NATIVE_PROJECT"])
    for attempt in range(3):
        folder = output / (name + "-" + str(attempt))
        manifest = folder / "manifest.json"
        if not folder.exists():
            command = ["bash", "scripts/softgym.sh", mode, "--config", str(config),
                       "--output", str(folder)] + extra
            print(name, flush=True)
            result = subprocess.run(command, cwd=runtime)
            if not manifest.exists():
                result.check_returncode()
        record = json.loads(manifest.read_text())
        if record["valid"] and record["status"] == "completed":
            return folder.name
        if "reset" not in record.get("failure_reason", "").lower():
            raise RuntimeError(str(manifest) + " " + record.get("failure_reason", "interrupted"))
    raise RuntimeError("Three rejected resets for " + name)


def main():
    (output / "configs").mkdir(parents=True, exist_ok=True)
    probe = json.loads((project / "configs/probe_visual.json").read_text())
    drape = json.loads((experiment / "config.yaml").read_text())
    paths = {}
    for material, spec in plan["materials"].items():
        stiffness = dict(stretch_stiffness=spec["stretch"], bend_stiffness=spec["bend"])
        paths[material] = {}
        for kind in ("lift", "pull"):
            paths[material][kind] = execute("probe", material + "-" + kind, dict(probe, **stiffness),
                                            ["--probe", kind, "--observation-seconds", "1.8"])
    (output / "probe-paths.json").write_text(json.dumps(paths, indent=2))
    for material, spec in plan["materials"].items():
        for repeat in plan["repeats"]:
            for release in plan["releases"]:
                name = f"{material}-r{repeat}-x{release:.3f}"
                settings = dict(drape, stretch_stiffness=spec["stretch"], bend_stiffness=spec["bend"],
                                seed=repeat, release_offset_x=release, record_every=50)
                paths[material][name] = execute("demo", name, settings, ["--mode", "drape"])
    (output / "paths.json").write_text(json.dumps(paths, indent=2))


if __name__ == "__main__":
    main()
