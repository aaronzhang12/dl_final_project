"""Matched small dynamics models. All dimensionality reductions are fitted on source cloths."""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
from torch import nn

from analyze import SETTINGS, TRAJECTORIES

ROOT = Path(__file__).resolve().parent / "results"
SEEDS = (11, 23, 37)


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


def prepare(data, train):
    source_meshes = np.concatenate([data[i][f"mesh_{a}"] for i in train for a in range(len(TRAJECTORIES))])
    geometry = PCA(n_components=16, svd_solver="randomized", random_state=23)
    geometry.fit(source_meshes.reshape(len(source_meshes), -1))
    scale = float(np.sqrt(geometry.explained_variance_[0]))

    def encode_mesh(mesh):
        return geometry.transform(mesh.reshape(len(mesh), -1)).astype("float32") / scale

    clips = []
    for item in data:
        frames = np.stack([np.array(Image.fromarray(frame).resize((32, 32), Image.Resampling.BOX))
                           for frame in item["frames"]]).astype("float32")
        clips.append((frames - frames[0]).reshape(len(frames), -1))
    appearance = PCA(n_components=8, svd_solver="randomized", random_state=23)
    appearance.fit(np.concatenate([clips[i] for i in train]))
    rgb = [appearance.transform(clip) / np.maximum(0.01, np.sqrt(appearance.explained_variance_))
           for clip in clips]
    features, labels, ids = [], [], []
    for i in train:
        prev = encode_mesh(data[i]["history"][:1])
        for a in range(len(TRAJECTORIES)):
            mesh = encode_mesh(data[i][f"mesh_{a}"])
            gripper = data[i][f"gripper_{a}"]
            previous = np.concatenate([prev, mesh[:-2]])
            features.append(np.column_stack([mesh[:-1], mesh[:-1] - previous,
                                             gripper[:-1] / 0.1, np.diff(gripper, axis=0) / 0.03]))
            labels.append(np.diff(mesh, axis=0))
            ids.extend([i] * (len(mesh)-1))
    training = (tensor(np.concatenate(features)), tensor(np.concatenate(labels)), torch.tensor(ids))
    return geometry, scale, encode_mesh, tensor(np.stack(rgb)), training


class ForwardModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.probe = nn.GRU(8, 8, batch_first=True)
        self.next_move = nn.Sequential(nn.Linear(46, 64), nn.SiLU(), nn.Linear(64, 64),
                                       nn.SiLU(), nn.Linear(64, 16))

    def context(self, frames):
        return self.probe(frames)[1][0]


def train_model(training, rgb, seed):
    torch.manual_seed(seed)
    model = ForwardModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    x, y, ids = training
    for _ in range(200):
        embeddings = model.context(rgb)
        pred = model.next_move(torch.cat([x, embeddings[ids]], dim=1))
        loss = torch.nn.functional.mse_loss(pred, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


def occupancy_iou(points, target):
    origin = np.minimum(points[:, :2].min(0), target[:, :2].min(0))
    grids = [set(map(tuple, np.floor((a[:, :2] - origin) / 0.01).astype(int))) for a in (points, target)]
    return len(grids[0] & grids[1]) / len(grids[0] | grids[1])


@torch.no_grad()
def evaluate(model, rgb, item, geometry, scale, encode_mesh):
    code = model.context(rgb[None])
    upper = item["initial"][:, 1] > 0
    target = item["initial"][~upper]
    planned, first_error = [], []
    for a in range(len(TRAJECTORIES)):
        gripper = item[f"gripper_{a}"]
        actions = np.diff(gripper, axis=0)
        previous, current = tensor(encode_mesh(item["history"])).split(1, dim=0)
        for t, action in enumerate(actions):
            features = torch.cat([current, current-previous, tensor(gripper[t:t+1] / 0.1),
                                  tensor(action[None] / 0.03), code], dim=1)
            previous, current = current, current + model.next_move(features)
            mesh = geometry.inverse_transform(current.numpy() * scale).reshape(-1, 3)
            if t == 0:
                truth = item[f"mesh_{a}"][1]
                first_error.append(np.linalg.norm(mesh[upper]-truth[upper], axis=1).mean())
        # Both models rank by predicted geometry at placement. The outcome
        # below is from the independent physical simulation after release.
        planned.append(occupancy_iou(mesh[upper], target))
    chosen = int(np.argmax(planned))
    return dict(action=chosen, executed_iou=float(item["scores"][chosen]),
                first_step_mm=float(1000 * np.mean(first_error)))


def main():
    torch.set_num_threads(1)
    data = [dict(np.load(ROOT / f"e{e}_b{b}.npz")) for e, b in SETTINGS]
    rows = []
    arms = ("feedback", "feedback_and_rgb")
    for i, setting in enumerate(SETTINGS):
        source = [j for j in range(len(data)) if j != i]
        geometry, scale, encode, rgb, training = prepare(data, source)
        for seed in SEEDS:
            record = dict(setting=setting, seed=seed)
            for arm in arms:
                # The two arms use the same layer widths and initial weights.
                observations = rgb if arm == "feedback_and_rgb" else torch.zeros_like(rgb)
                model = train_model(training, observations, seed)
                record[arm] = evaluate(model, observations[i], data[i], geometry, scale, encode)
                if arm == "feedback_and_rgb":
                    # Counterfactual inputs only. Reuse these exact weights,
                    # the target's folding observations and the physical outcomes.
                    wrong = [evaluate(model, rgb[j], data[i], geometry, scale, encode)
                             for j in source]
                    record["wrong_cloth_mean_iou"] = float(np.mean([w["executed_iou"] for w in wrong]))
                    record["wrong_cloth_actions"] = [w["action"] for w in wrong]
                    record["mean_source_clip_iou"] = evaluate(
                        model, rgb[source].mean(0), data[i], geometry, scale, encode)["executed_iou"]
            rows.append(record)
    means = {arm: {metric: float(np.mean([r[arm][metric] for r in rows]))
                   for metric in ("executed_iou", "first_step_mm")} for arm in arms}
    controls = {key: float(np.mean([r[key] for r in rows]))
                for key in ("wrong_cloth_mean_iou", "mean_source_clip_iou")}
    summary = {"means": means, "clip_controls": controls, "rows": rows}
    (ROOT / "learned.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"means": means, "clip_controls": controls}, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
