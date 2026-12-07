"""Train and score models that choose a rail release after watching the cloth being picked up.

    python learn_pickup.py EXPERIMENT train    # fit on training cloths, score on validation cloths
    python learn_pickup.py EXPERIMENT test     # score every method once on the held-out test cloths

EXPERIMENT/design.json names the data experiment whose runs hold every (cloth, start, release)
outcome, so scoring a choice is a lookup of an executed drape, not a prediction.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cloth_transfer.evaluation.fixed_release import fit_fixed_releases
from cloth_transfer.evaluation.rail import RailRuns
from cloth_transfer.models.pickup_net import PickupNet, StateNet, choose_release, outcome_loss


def read_json(path):
    return json.loads(path.read_text())


def pickup_clip(folder, frames, crop):
    """Evenly spaced lift and hold frames, ending on the last hold frame, cropped to the cloth."""
    record = [f for f in read_json(folder / "manifest.json")["frames"] if f["phase"] in ("lift", "hold")]
    chosen = np.linspace(len(record) / frames - 1, len(record) - 1, frames).round().astype(int)
    return np.stack([np.asarray(Image.open(folder / record[i]["path"]).convert("L"))[:crop, :crop] for i in chosen])


class Data:
    """One row per executed drape of the listed cloths: its pickup clip, its cloth and start,
    and the outcomes of all releases for that cloth and start."""

    def __init__(self, plan, settings, runs, bends, cache):
        self.releases = plan["groups"][0]["releases"]
        self.keys = list(itertools.product(bends, plan["starts"], self.releases))
        self.share = np.array([[runs.outcome((b, s, r)).far_share for r in self.releases] for b, s, _ in self.keys])
        self.held = np.array([[runs.outcome((b, s, r)).on_rail for r in self.releases] for b, s, _ in self.keys], dtype=float)
        self.state = np.array([[np.log(b), s / 0.01] for b, s, _ in self.keys])
        clips = []
        for key in self.keys:
            path = cache / "{}_{}_{}.npy".format(*key)
            if not path.exists():
                np.save(path, pickup_clip(runs.paths[key], settings["frames"], settings["crop"]))
            clips.append(np.load(path))
        self.clips = np.stack(clips).astype(np.float32) / 255.0

    def canonical(self):
        """Rows whose own release is the first one: one pickup per cloth and start."""
        return [i for i, key in enumerate(self.keys) if key[2] == self.releases[0]]


def tensors(data, rows, device):
    pick = lambda array: torch.tensor(array[rows], dtype=torch.float32, device=device)
    return pick(data.clips), pick(data.state), pick(data.share), pick(data.held)


def fit_network(kind, train, validation, settings, seed, device):
    torch.manual_seed(seed)
    releases = len(train.releases)
    model = (PickupNet(settings["frames"], releases, settings["crop"]) if kind == "pickup" else StateNet(releases)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    everything = list(range(len(train.keys)))
    clips, state, share, held = tensors(train, everything, device)
    v_clips, v_state, v_share, v_held = tensors(validation, list(range(len(validation.keys))), device)
    inputs, v_inputs = (clips, v_clips) if kind == "pickup" else (state, v_state)
    steps = settings["epochs"] * (len(everything) // settings["batch"])
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, settings["lr"], total_steps=steps)
    generator = torch.Generator().manual_seed(seed)
    best, best_state, history = float("inf"), None, []
    for epoch in range(settings["epochs"]):
        model.train()
        order = torch.randperm(len(everything), generator=generator).to(device)
        for start in range(0, len(order) - settings["batch"] + 1, settings["batch"]):
            rows = order[start:start + settings["batch"]]
            batch = inputs[rows]
            if kind == "pickup":
                batch = batch + settings["pixel_noise"] * torch.randn_like(batch)
            loss = outcome_loss(*model(batch), share[rows], held[rows])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        model.eval()
        with torch.no_grad():
            value = outcome_loss(*model(v_inputs), v_share, v_held).item()
        history.append(value)
        if value < best:
            best, best_state = value, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model.cpu().eval(), {"best_validation_loss": best, "best_epoch": int(np.argmin(history)),
                                "parameters": sum(p.numel() for p in model.parameters())}


def network_predictions(model, kind, data, rows):
    clips, state, _, _ = tensors(data, rows, "cpu")
    with torch.no_grad():
        share, held = model(clips if kind == "pickup" else state)
    return share, torch.sigmoid(held)


def fit_components(train, settings):
    """Small non-deep baseline on the same frames: PCA, then a two-layer network (after rail_policy)."""
    model = make_pipeline(PCA(n_components=settings["pca_components"], svd_solver="randomized", random_state=0),
                          StandardScaler(),
                          MLPRegressor(hidden_layer_sizes=(16, 8), activation="tanh", solver="lbfgs", alpha=0.1,
                                       random_state=0, max_iter=1500))
    model.fit(train.clips.reshape(len(train.keys), -1), np.hstack([train.share, train.held]))
    return model


def component_predictions(model, data, rows):
    out = torch.tensor(model.predict(data.clips[rows].reshape(len(rows), -1)), dtype=torch.float32)
    share, held = out.chunk(2, dim=1)
    return share, held.clamp(0, 1)


def tasks(plan, runs, data):
    """One task per cloth, start and demonstrated goal: match the firm cloth's far-side share."""
    rows = []
    for row in data.canonical():
        bend, start, _ = data.keys[row]
        for goal in plan["reference_releases"]:
            reference = runs.outcome((plan["reference_bend"], start, goal))
            if not reference.on_rail:
                raise ValueError("A reference demonstration missed the rail")
            rows.append((row, bend, start, goal, reference.far_share))
    return rows


def score(task_rows, data, choices):
    """Executed miss, in percentage points, of the release index chosen for each task."""
    errors, misses = [], []
    for (row, _, _, _, reference), choice in zip(task_rows, choices):
        errors.append(100 * abs(data.share[row, choice] - reference))
        misses.append(not data.held[row, choice])
    return np.array(errors), np.array(misses)


def evaluate(plan, runs, data, models, fixed, settings):
    task_rows = tasks(plan, runs, data)
    rows = [t[0] for t in task_rows]
    reference = torch.tensor([t[4] for t in task_rows], dtype=torch.float32)
    releases = data.releases
    results = {}

    def add(name, choices):
        errors, misses = score(task_rows, data, choices)
        results.setdefault(name, []).append((errors, misses, [releases[c] for c in choices]))

    add("copy the demonstrated release", [releases.index(t[3]) for t in task_rows])
    add("best fixed release per goal", [releases.index(fixed[t[3]]) for t in task_rows])
    cost = np.abs(data.share[rows] - reference.numpy()[:, None]) + (1 - data.held[rows])
    add("best of the four releases (hindsight)", cost.argmin(axis=1).tolist())
    share, held = component_predictions(models["components"], data, rows)
    add("PCA + small network on pickup frames", choose_release(share, held, reference, settings["miss_penalty"]).tolist())
    for kind, name in (("pickup", "CNN on pickup frames"), ("state", "network told stiffness and start")):
        for model in models[kind]:
            share, held = network_predictions(model, kind, data, rows)
            add(name, choose_release(share, held, reference, settings["miss_penalty"]).tolist())
    # Control: the same CNN shown the pickup of a different cloth (half the stiffness list away), same start.
    bends = sorted({key[0] for key in data.keys})
    other = [data.keys.index((bends[(bends.index(t[1]) + len(bends) // 2) % len(bends)], t[2], releases[0]))
             for t in task_rows]
    for model in models["pickup"]:
        share, held = network_predictions(model, "pickup", data, other)
        add("CNN shown another cloth's pickup", choose_release(share, held, reference, settings["miss_penalty"]).tolist())

    summary, per_task = {}, {}
    for name, runs_of_method in results.items():
        means = [float(e.mean()) for e, _, _ in runs_of_method]
        per_task[name] = np.mean([e for e, _, _ in runs_of_method], axis=0)
        summary[name] = {"mean_error_pp": float(np.mean(means)), "min_over_seeds": min(means), "max_over_seeds": max(means),
                         "seeds": len(means), "missed_hangs_per_seed": [int(m.sum()) for _, m, _ in runs_of_method],
                         "tasks": len(task_rows)}
    random = np.random.default_rng(0)
    draws = random.integers(0, len(task_rows), (10000, len(task_rows)))
    cnn = per_task["CNN on pickup frames"]
    for other in ("best fixed release per goal", "network told stiffness and start",
                  "PCA + small network on pickup frames", "CNN shown another cloth's pickup"):
        difference = cnn - per_task[other]
        low, high = np.percentile(difference[draws].mean(axis=1), [2.5, 97.5])
        summary["CNN on pickup frames"]["minus " + other] = {"mean": float(difference.mean()), "ci95": [float(low), float(high)]}
    detail = [{"bend": t[1], "start": t[2], "goal": t[3], "reference_share": t[4],
               **{name: float(per_task[name][i]) for name in per_task}} for i, t in enumerate(task_rows)]
    return {"summary": summary, "tasks": detail}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("stage", choices=["train", "test"])
    args = parser.parse_args()
    experiment = args.experiment.resolve()
    project = experiment.parents[1]
    settings = read_json(experiment / "design.json")
    source = project / "experiments" / settings["data"]
    plan = read_json(source / "design.json")
    runs = RailRuns(project / read_json(source / "provenance.json")["output_directory"], plan.get("mode", "drape"))
    output = project / read_json(experiment / "provenance.json")["output_directory"]
    cache = output / "clips"
    cache.mkdir(parents=True, exist_ok=True)
    fixed, _ = fit_fixed_releases(plan, runs)
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"

    if args.stage == "train":
        train = Data(plan, settings, runs, plan["training_bends"], cache)
        validation = Data(plan, settings, runs, plan["validation_bends"], cache)
        models, training = {"components": fit_components(train, settings), "pickup": [], "state": []}, {}
        for kind in ("pickup", "state"):
            for seed in settings["seeds"]:
                model, stats = fit_network(kind, train, validation, settings, seed, device)
                torch.save(model.state_dict(), output / "{}_seed{}.pt".format(kind, seed))
                models[kind].append(model)
                training["{}_seed{}".format(kind, seed)] = stats
                print(kind, seed, stats, flush=True)
        import joblib
        joblib.dump(models["components"], output / "components.joblib")
        results = evaluate(plan, runs, validation, models, fixed, settings)
        results["training"] = training
        results["fixed_releases"] = {str(k): v for k, v in fixed.items()}
        (output / "validation_scores.json").write_text(json.dumps(results, indent=1) + "\n")
    else:
        import joblib
        test = Data(plan, settings, runs, plan["test_bends"], cache)
        releases = len(test.releases)
        models = {"components": joblib.load(output / "components.joblib"), "pickup": [], "state": []}
        for kind in ("pickup", "state"):
            for seed in settings["seeds"]:
                model = PickupNet(settings["frames"], releases, settings["crop"]) if kind == "pickup" else StateNet(releases)
                model.load_state_dict(torch.load(output / "{}_seed{}.pt".format(kind, seed)))
                models[kind].append(model.eval())
        results = evaluate(plan, runs, test, models, fixed, settings)
        (output / "test_scores.json").write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps(results["summary"], indent=1))


if __name__ == "__main__":
    main()
