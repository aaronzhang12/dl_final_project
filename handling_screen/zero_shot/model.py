"""RGB-only selectors, validation checkpoint selection and frozen predictions."""

import argparse
import hashlib
from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED
import json
import sys
import numpy as np
import torch
from torch import nn
from bank import ART, frozen_file, DATA, HERE, GOALS, ACTIONS, groups, objects, score

sys.path.insert(0, str(HERE.parent / "motion_v2"))
from unseen import Forward, pixels, actions, track  # noqa: E402

torch.set_num_threads(2)
SEEDS = (31, 67)
PROBES = {"both": [0, 1], "tray": [1, 1], "nudge": [0, 0]}
MODES = ["image"] + [
    f"{method}-{view}"
    for method in ("pooled", "ordered", "shuffle", "tracked")
    for view in PROBES
]
CHECKPOINTS = (20, 50, 90)


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def inputs(split):
    clips = []
    views = []
    descriptors = []
    labels = []
    for g in groups(split):
        with np.load(DATA / split / f"{g}.npz") as f:
            c = f["clips"]
            v = f["views"]
            clips.append(pixels(c))
            views.append(pixels(v[:, None, None])[:, 0, 0])
            descriptors.append(
                torch.FloatTensor(
                    np.stack([track(c[:, ix]) for ix in PROBES.values()], 1)
                )
            )
            if split != "test":
                poses = f["poses"].reshape(4, 2, 16, 3)
                labels.extend(
                    score(obj, row)[..., 0] for obj, row in zip(objects(g), poses)
                )
    return (torch.cat(clips), torch.cat(views), torch.cat(descriptors)), (
        torch.FloatTensor(np.concatenate(labels)) if labels else None
    )


class Selector(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        self.method, _, self.view = name.partition("-")
        if name != "image":
            self.encoder = Forward(self.method)
            del self.encoder.head
        self.still = nn.Sequential(
            nn.Linear(768, 48), nn.LayerNorm(48), nn.GELU(), nn.Linear(48, 16)
        )
        self.head = nn.Sequential(
            nn.Linear(30, 96), nn.GELU(), nn.Linear(96, 64), nn.GELU(), nn.Linear(64, 1)
        )
        self.register_buffer("programs", actions(ACTIONS))
        self.register_buffer("goals", torch.FloatTensor(GOALS / [100, 20, 1]))
        self.register_buffer("mu", torch.zeros(32))
        self.register_buffer("sd", torch.ones(32))

    def forward(self, data, rows, goal_ids, donors=None, swap=None):
        clips, views, tracked = data
        v = self.still(views[rows])
        if self.name == "image":
            z = v.new_zeros(len(v), 8)
        else:
            src = rows if donors is None else donors
            if self.method == "tracked":
                t = tracked[src, list(PROBES).index(self.view)]
                z = self.encoder.encode((t - self.mu) / self.sd)
            else:
                clip = clips[src][:, PROBES[self.view]]
                if swap in ("tray", "nudge"):
                    assert self.view == "both"
                    probe = 1 if swap == "tray" else 0
                    clip = clips[rows].clone()
                    clip[:, probe] = clips[src, probe]
                z = self.encoder.encode(clip)
        n = len(v)
        g = len(goal_ids[0])
        a = len(self.programs)
        state = torch.cat([z, v], -1)[:, None, None].expand(n, g, a, -1)
        goal = self.goals[goal_ids][:, :, None].expand(n, g, a, -1)
        cmd = self.programs[None, None].expand(n, g, a, -1)
        return self.head(torch.cat([state, goal, cmd], -1)).squeeze(-1)


@torch.no_grad()
def picks(model, data, swap=None):
    model.eval()
    # Identical shuffle schedule for matched and donor evaluations. Restore training RNG.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(76221)
        out = []
        for rows in torch.arange(len(data[1])).split(64):
            donor = (
                rows ^ 2 if swap else None
            )  # variant xor 1; two bundle rows per variant
            goals = torch.arange(len(GOALS)).expand(len(rows), -1)
            vals = [
                model(data, rows, goals, donor, swap)
                for _ in range(8 if model.method == "shuffle" else 1)
            ]
            out.append(torch.stack(vals).mean(0).argmin(-1))
    return torch.cat(out)


def chosen_mean(y, indices):
    return y.gather(2, indices[:, :, None]).mean().item()


def fit(still_controls=False):
    manifest_path = ART / ("still-freeze.json" if still_controls else "freeze.json")
    if manifest_path.exists():
        raise RuntimeError(
            "Validation selection already frozen; use the saved checkpoints."
        )
    src, y = inputs("train")
    val, vy = inputs("validation")
    ckpt = DATA / "weights"
    ckpt.mkdir(parents=True, exist_ok=True)
    common = y.mean(0).argmin(-1)
    scores = {"shared": chosen_mean(vy, common.expand(len(vy), -1))}
    record = {}
    modes = [f"static-{v}" for v in PROBES] if still_controls else MODES
    for name in modes:
        for seed in SEEDS:
            key = f"{name}_{seed}"
            torch.manual_seed(seed)
            net = Selector(name)
            if net.method == "tracked":
                t = src[2][:, list(PROBES).index(net.view)]
                net.mu.copy_(t.mean(0))
                net.sd.copy_(t.std(0).clamp_min(0.05))
            opt = torch.optim.AdamW(net.parameters(), lr=0.001)
            trace = {}
            best = float("inf")
            path = ckpt / (key + ".pt")
            for epoch in range(1, max(CHECKPOINTS) + 1):
                net.train()
                for ix in torch.randperm(len(y)).split(64):
                    goals = torch.randint(len(GOALS), (len(ix), 1))
                    pred = net(src, ix, goals)
                    loss = nn.functional.mse_loss(pred, y[ix[:, None], goals] / 60)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                if epoch in CHECKPOINTS:
                    error = chosen_mean(vy, picks(net, val))
                    trace[epoch] = error
                    if error < best:
                        best = error
                        best_epoch = epoch
                        torch.save(net.state_dict(), path)
            record[key] = {
                "epoch": best_epoch,
                "validation_mm": trace,
                "sha256": digest(path),
            }
            scores[key] = best
            print(key, round(best, 2), best_epoch, flush=True)
    baseline = (
        None
        if still_controls
        else (
            "image"
            if np.mean([scores[f"image_{s}"] for s in SEEDS]) < scores["shared"]
            else "shared"
        )
    )
    manifest = dict(
        checkpoints=record,
        shared_actions=common.tolist(),
        validation=scores,
        baseline=baseline,
        protocol_sha256=digest(HERE / "PROTOCOL.md"),
        weights_directory=(
            "cache/weights"
            if ART != HERE
            else str(ckpt.relative_to(HERE.parent.parent))
        ),
    )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


def test_choices():
    manifest = json.loads(frozen_file("freeze.json").read_text())
    assert manifest["protocol_sha256"] == digest(HERE / "PROTOCOL.md")
    still = json.loads(frozen_file("still-freeze.json").read_text())
    assert still["protocol_sha256"] == manifest["protocol_sha256"]
    manifest["checkpoints"].update(still["checkpoints"])
    data, _ = inputs("test")
    n = len(data[1])
    choices = {"shared": np.tile(manifest["shared_actions"], (n, 1))}
    for name in MODES + [f"static-{v}" for v in PROBES]:
        for seed in SEEDS:
            key = f"{name}_{seed}"
            path = DATA / "weights" / (key + ".pt")
            if path.exists():
                weight_bytes = path.read_bytes()
            else:
                with ZipFile(frozen_file("weights.zip")) as bundle:
                    weight_bytes = bundle.read(key + ".pt")
            assert (
                hashlib.sha256(weight_bytes).hexdigest()
                == manifest["checkpoints"][key]["sha256"]
            )
            net = Selector(name)
            net.load_state_dict(torch.load(BytesIO(weight_bytes), weights_only=True))
            choices[key] = picks(net, data).numpy()
            if net.method in ("ordered", "pooled", "tracked"):
                choices[key + "_wrong_load"] = picks(net, data, "all").numpy()
            if name == "ordered-both":
                for what in ("tray", "nudge"):
                    choices[key + "_wrong_" + what] = picks(net, data, what).numpy()
    np.savez_compressed(DATA / "choices.npz", **choices)
    print(len(choices), "frozen decision arrays", flush=True)


def bundle_weights():
    """Package the exact validation-selected weights, with per-member hash checks."""
    temp = ART / "weights.partial.zip"
    with ZipFile(temp, "w", compression=ZIP_DEFLATED) as bundle:
        for manifest_name in ("freeze.json", "still-freeze.json"):
            checkpoint = json.loads(frozen_file(manifest_name).read_text())[
                "checkpoints"
            ]
            for key, meta in checkpoint.items():
                path = DATA / "weights" / (key + ".pt")
                assert digest(path) == meta["sha256"]
                bundle.write(path, path.name)
    temp.replace(ART / "weights.zip")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["fit", "fit-stills", "choose", "bundle"])
    stage = ap.parse_args().stage
    if stage == "choose":
        test_choices()
    elif stage == "bundle":
        bundle_weights()
    else:
        fit(stage == "fit-stills")
