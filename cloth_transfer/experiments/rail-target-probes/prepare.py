import argparse
import hashlib
import json

from collect import output, plan, project


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def stage_reference():
    reference = output / "reference"
    # Make the staged package take precedence over an installed cloth_transfer.
    files = ["src/cloth_transfer/__init__.py",
             "scripts/cache_comparison.py", "scripts/train_predictor.py", "scripts/train_encoder.py",
             "src/cloth_transfer/data/features.py", "src/cloth_transfer/data/learning.py",
             "src/cloth_transfer/models/quality_predictor.py", "src/cloth_transfer/models/material_encoder.py",
             "src/cloth_transfer/evaluation/selection.py", "containers/learning.lock.json"]
    for name in files:
        path = reference / name
        path.parent.mkdir(parents=True, exist_ok=True)
        # The training sources are shipped with the project, including in ZIP exports.
        # Normalize Windows checkouts before adapting the folding action schema.
        blob = (project / name).read_bytes().replace(b"\r\n", b"\n")
        if name.endswith("/learning.py"):
            first = blob.index(b"ACTION_FIELDS = ")
            last = blob.index(b"\n\n", first)
            blob = blob[:first] + b'ACTION_FIELDS = ("release_offset_x", "requested_overhang")' + blob[last:]
        path.write_bytes(blob)


def rgb(folder, frame, output=output):
    path = folder / frame["path"]
    return dict(path=path.relative_to(output).as_posix(), time=frame["time"],
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def manifest(plan=plan, output=output):
    import numpy as np
    from cloth_transfer.evaluation.rail import measure_drape

    paths = read(output / "paths.json")
    contexts, rows, protocols = [], [], {}
    for material, spec in plan["materials"].items():
        stiffness = [spec["stretch"], spec["bend"], 0.9]
        for repeat in plan["repeats"]:
            context = dict(material_id=material, context_id=str(repeat), split=spec["split"],
                           stiffness=stiffness, appearance_seed=100 + repeat, probes={})
            for index, kind in enumerate(("lift", "pull")):
                folder = output / paths[material][kind]
                record = read(folder / "manifest.json")
                assert record["valid"] and record["probe"] == kind
                assert [record["settings"][k + "_stiffness"] for k in ("stretch", "bend", "shear")] == stiffness
                assert read(folder / "model_frames.json")["rgb_frames"] == [f["path"] for f in record["frames"]]
                protocol = record["commands_sha256"]
                if protocols.setdefault(kind, protocol) != protocol:
                    raise ValueError(f"Inconsistent {kind} commands for {material}")
                context["probes"][kind] = dict(
                    stiffness=stiffness, appearance_seed=200 + 2 * repeat + index,
                    protocol_sha256=protocol, frames=[rgb(folder, frame, output) for frame in record["frames"]])
            for release in plan["releases"]:
                key = f"{material}-r{repeat}-x{release:.3f}"
                folder = output / paths[material][key]
                record = read(folder / "manifest.json")
                settings = record["settings"]
                assert record["valid"] and record["released"] and settings["seed"] == repeat
                assert settings["release_offset_x"] == release
                assert [settings[k + "_stiffness"] for k in ("stretch", "bend", "shear")] == stiffness
                if release == plan["releases"][0]:
                    frame = next(f for f in reversed(record["frames"]) if f["phase"] == "hold")
                    first_motion = next(c for c in record["commands"] if c["phase"] == "drape")
                    assert frame["time"] < first_motion["time"]
                    context.update(image=dict(rgb(folder, frame, output), crop=None), task_start_time=frame["time"])
                with np.load(folder / "geometry.npz") as data:
                    drape = measure_drape(data["final"], settings)
                for goal in plan["goals"]:
                    error = abs(drape.far_share - goal)
                    rows.append(dict(episode_id=f"{key}-g{goal}", material_id=material, context_id=str(repeat),
                                     action=[release, goal], candidate_id=f"{release:.3f}",
                                     quality=-(error + int(not drape.on_rail)), error_pp=100*error,
                                     on_rail=drape.on_rail, far_share=drape.far_share))
            contexts.append(context)
    write(output / "manifest.json", dict(schema_version=1, status="reviewed", purpose="rail_probe_comparison",
                                         contexts=contexts, folds=rows, probe_protocol_sha256=protocols))


def group_goals():
    index = read(output / "cache/fold-index.json")
    for row in index["records"]:
        row["context_id"] = f'{row["context_id"]}-g{row["action"][1]}'
    write(output / "cache/rail-index.json", index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("reference", "manifest", "group-goals"))
    args = parser.parse_args()
    {"reference": stage_reference, "manifest": manifest, "group-goals": group_goals}[args.stage]()
