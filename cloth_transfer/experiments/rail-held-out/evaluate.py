import argparse
from collections import defaultdict
from itertools import product
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

import numpy as np
import torch
from run import check_lock, collect, design, materials, out, read, write

reference = collect.output / "reference"
sys.path.insert(0, str(reference / "src"))
from cloth_transfer.data.features import appearance, encode_clip, file_hash, pool_tokens, preprocess
from cloth_transfer.models.quality_predictor import QualityPredictor


def frozen_predictors():
    models = {}
    for key in design["checkpoints"]:
        checkpoint = torch.load(collect.output / key / "predictor.pt", weights_only=True, map_location="cpu")
        model = QualityPredictor(2, checkpoint["method"])
        model.load_state_dict(checkpoint["model"])
        models[key] = (model.eval(), checkpoint["action_mean"], checkpoint["action_std"])
    return models


def choose(models, image, probes, goal):
    actions = torch.tensor([[release, goal] for release in design["releases"]], dtype=torch.float32)
    selected = {"fixed": design["fixed"][design["goals"].index(goal)]}
    for key, (model, center, scale) in models.items():
        scores = model(image.expand(len(actions), -1), (actions - center) / scale,
                       probes=probes.expand(len(actions), -1, -1, -1))
        if not torch.isfinite(scores).all():
            raise ValueError("Non-finite prediction")
        selected[key] = design["releases"][int(scores.argmax())]
    return selected


def verify_original_choices(models):
    cache = collect.output / "cache"
    expected = read(collect.experiment / "results.json")
    recorded = defaultdict(set)
    seen = set()
    for row in read(cache / "rail-index.json")["records"]:
        goal = row["action"][1]
        key = row["material_id"], row["context_id"]
        if row["split"] != "validation" or key in seen:
            continue
        seen.add(key)
        with np.load(cache / row["path"]) as data:
            selected = choose(models, torch.from_numpy(data["image"]), torch.from_numpy(data["probes"]), goal)
        repeat = row["context_id"].split("-")[0]
        for model in models:
            release = selected[model]
            recorded[model].add(f"{key[0]}-r{repeat}-x{release:.3f}-g{goal}")
    original = {f"seed-{row['seed']}/{row['method']}": set(row["choices"]) for row in expected["models"]}
    if recorded != original:
        raise ValueError("Frozen models did not reproduce the validation choices")


def backbone(directory):
    source, weights = directory / "source", directory / "backbone.pth"
    lock = read(reference / "containers/learning.lock.json")
    commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if commit != lock["dino_commit"] or file_hash(weights) != lock["checkpoint_sha256"]:
        raise ValueError("DINOv2 source or weights changed")
    os.environ["XFORMERS_DISABLED"] = "1"
    network = torch.hub.load(str(source), "dinov2_vits14", source="local", pretrained=False)
    network.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return network.eval().requires_grad_(False)


def predict_material(network, models, name, original):
    folder = out / name
    manifest = read(folder / "manifest.json")
    if manifest["probe_protocol_sha256"] != original["probe_protocol_sha256"]:
        raise ValueError("Probe commands differ from the original comparison")
    original_probes = original["contexts"][0]["probes"]
    decisions = []
    for context in manifest["contexts"]:
        spec = context["image"]
        if context["split"] != "test" or context["material_id"] != name or spec["time"] != context["task_start_time"]:
            raise ValueError(f"Incorrect test context for {name}")
        image = preprocess(folder / spec["path"], appearance(context["appearance_seed"]))
        feature = pool_tokens(network.forward_features(image[None]))
        clips = []
        for kind in ("lift", "pull"):
            clip = context["probes"][kind]
            expected_times = [frame["time"] for frame in original_probes[kind]["frames"]]
            if [frame["time"] for frame in clip["frames"]] != expected_times:
                raise ValueError(f"Unexpected {kind} timing for {name}")
            frames = [folder / frame["path"] for frame in clip["frames"]]
            clips.append(encode_clip(network, frames, appearance(clip["appearance_seed"]), "cpu", batch_size=1))
        probes = torch.from_numpy(np.stack(clips))
        for goal in design["goals"]:
            decisions.append(dict(repeat=int(context["context_id"]), goal=goal,
                                  releases=choose(models, feature, probes, goal)))
    return decisions


def summarize(cases):
    summary = {}
    winners = [case["methods"]["hindsight"]["release"] for case in cases]
    for method in cases[0]["methods"]:
        selections = [case["methods"][method] for case in cases]
        summary[method] = dict(
            decisions=len(cases),
            mean_error_pp=mean(row["error_pp"] for row in selections),
            missed_hangs=sum(not row["on_rail"] for row in selections),
            best_release_count=sum(row["release"] == best for row, best in zip(selections, winners)),
        )
    return summary


def score_material(name):
    folder = out / name
    rows = read(folder / "manifest.json")["folds"]
    choices = read(folder / "choices.json")
    measured = {(int(row["context_id"]), *row["action"]): row for row in rows}
    expected = set(product(design["repeats"], design["releases"], design["goals"]))
    if len(rows) != len(expected) or measured.keys() != expected:
        raise ValueError(f"Incomplete or duplicate drapes for {name}")
    tasks = set(product(design["repeats"], design["goals"]))
    if len(choices) != len(tasks) or {(case["repeat"], case["goal"]) for case in choices} != tasks:
        raise ValueError(f"Incomplete or duplicate choices for {name}")

    cases = []
    for case in choices:
        repeat, goal = case["repeat"], case["goal"]
        releases = case["releases"]
        if releases.keys() != {"fixed", *design["checkpoints"]}:
            raise ValueError(f"Unexpected set of predictors for {name}")
        grid = {release: measured[repeat, release, goal] for release in design["releases"]}
        best = max(grid, key=lambda release: grid[release]["quality"])
        methods = {}
        for method, release in dict(releases, hindsight=best).items():
            row = grid[release]
            methods[method] = dict(release=release, error_pp=row["error_pp"], on_rail=row["on_rail"])
        cases.append(dict(material=name, repeat=repeat, goal=goal, methods=methods))
    return cases


def score():
    cases = []
    by_material = {}
    for name in materials:
        material_cases = score_material(name)
        by_material[name] = summarize(material_cases)
        cases.extend(material_cases)
    write(out / "results.json", dict(overall=summarize(cases), by_material=by_material, choices=cases))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dino", type=Path)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if not args.audit_only and args.dino is None:
        parser.error("--dino is required for test predictions")
    check_lock()
    models = frozen_predictors()
    verify_original_choices(models)
    print("Reproduced the original validation choices for all four predictors.", flush=True)
    if args.audit_only:
        return
    network = backbone(args.dino)
    original = read(collect.output / "manifest.json")
    for name in materials:
        write(out / name / "choices.json", predict_material(network, models, name, original))
        print(f"Scored {name}", flush=True)
    score()


if __name__ == "__main__":
    main()
