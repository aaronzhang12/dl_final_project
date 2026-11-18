"""Does a practically steerable cart still need a learned material code?"""

from itertools import product
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from learn import features
from transfer import load_model
from collect import camera
from sim import objects, actions, PROBES, GOALS, simulate, wrap, D

ROUTES = np.array(list(product(np.deg2rad([-28, 0, 28]), [0.55, 0.85, 1.15])))


def make(groups, source):
    props = objects(groups)
    ids = np.repeat(groups, 4) * 4 + np.tile(np.arange(4), len(groups))
    if source:
        props, ids = props[ids % 4 != 3], ids[ids % 4 != 3]
    probes = []
    for i, cmd in enumerate(PROBES):
        _, frames = simulate(
            "cart",
            props,
            np.tile(cmd, (len(props), 1)),
            13 * (ids // 4) + 71000 + i,
            probe=True,
            capture=True,
        )
        probes.append(
            np.array(
                [
                    [camera(f, p) for f in clip]
                    for clip, p in zip(frames.swapaxes(0, 1), props)
                ]
            )
        )
    x, _ = features({"clips": np.stack(probes, 1)})
    poses = []
    for rep in (0, 1):
        trajectories = []
        for i in range(0, len(props), 12):
            p = props[i : i + 12]
            n = len(p)
            goals = np.tile(np.repeat(GOALS, len(ROUTES) + 1, 0), (n, 1))
            routes = np.tile(np.vstack([ROUTES, ROUTES[4]]), (n * len(GOALS), 1))
            feedback = np.tile([True] * len(ROUTES) + [False], n * len(GOALS))
            repeats = len(GOALS) * (len(ROUTES) + 1)
            q, _ = simulate(
                "cart",
                np.repeat(p, repeats, 0),
                np.tile(actions(4, 1), (n * repeats, 1)),
                np.repeat((ids[i : i + 12] // 4) * 13 + 49000 + rep, repeats),
                handle=(goals, *routes.T, feedback),
            )
            trajectories.append(q.reshape(n, len(GOALS), len(ROUTES) + 1, 5))
        poses.append(np.concatenate(trajectories))
    poses = np.stack(poses, 1)
    diff = poses[..., :2] - GOALS[None, None, :, None, :2]
    xy = np.linalg.norm(diff, axis=-1)
    ang = abs(wrap(poses[..., 2] - GOALS[None, None, :, None, 2]))
    cost = 1000 * xy + 50 * ang + 40 * poses[..., 3]
    succ = (xy < 0.020) & (ang < np.deg2rad(15)) & (poses[..., 3] == 0)
    return x, cost, np.stack([cost, succ, xy * 1000, poses[..., 3]], -1), ids


def main():
    x, train, _, _ = make(np.arange(24), True)
    xe, ev, actual, ids = make(np.arange(1301, 1325), False)
    inp = torch.FloatTensor(
        np.column_stack(
            [
                np.repeat(
                    (GOALS - [0.14, 0, 0]) / [0.02, 0.015, 0.21], len(ROUTES), axis=0
                ),
                np.tile((ROUTES - [0, 0.85]) / [0.5, 0.3], (len(GOALS), 1)),
            ]
        )
    )
    target = torch.FloatTensor(train[:, :, :, :9].mean(1).reshape(len(x), -1) / 50)

    def score(idx):
        picked = np.take_along_axis(actual, idx[:, None, :, None, None], axis=3)[
            :, :, :, 0
        ].mean((1, 2))
        return {
            "all": picked.mean(0).tolist(),
            "held_combo": picked[ids % 4 == 3].mean(0).tolist(),
        }

    out = {}
    for name, action in [("center_open", 9), ("center_feedback", 4)]:
        out[name] = score(np.full((len(xe), len(GOALS)), action))
    shared = train[:, :, :, :9].mean((0, 1)).argmin(-1)
    out["source_shared_by_goal"] = score(np.tile(shared, (len(xe), 1)))
    for seed in (31, 67):
        for mode in ("static", "pooled", "ordered"):
            model = load_model("cart", mode, seed)
            with torch.no_grad():
                z, ze = model.encode(x), model.encode(xe)

            def inputs(emb):
                return torch.cat(
                    [
                        emb[:, None].expand(-1, len(inp), -1),
                        inp[None].expand(len(emb), -1, -1),
                    ],
                    -1,
                )

            torch.manual_seed(seed)
            head = nn.Sequential(
                nn.Linear(13, 64),
                nn.GELU(),
                nn.Linear(64, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )
            opt = torch.optim.AdamW(head.parameters(), lr=0.002)
            for step in range(360):
                pred = head(inputs(z)).squeeze(-1)
                loss = F.smooth_l1_loss(pred, target, beta=0.10)
                opt.zero_grad()
                loss.backward()
                opt.step()
            for name, flip in [("own", 0), ("wrong_material", 2), ("wrong_ballast", 1)]:
                with torch.no_grad():
                    idx = (
                        head(inputs(ze[np.arange(len(xe)) ^ flip]))
                        .reshape(len(xe), len(GOALS), len(ROUTES))
                        .argmin(-1)
                        .numpy()
                    )
                out[f"{mode}-{seed}-{name}"] = score(idx)
    scores = []
    for r in (0, 1):
        idx = ev[:, r, :, :9].argmin(-1)
        scores.append(
            np.take_along_axis(actual[:, 1 - r], idx[:, :, None, None], axis=2)[
                :, :, 0
            ].mean((0, 1))
        )
    out["cross_repeat_reference"] = np.mean(scores, 0).tolist()
    out["available_success"] = float(actual[:, :, :, :9, 1].any(-1).mean())
    (D / "handle.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
