"""Rank feed trajectories on new strips using videos before the approach."""

import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sheet import D, BANK, execute

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docking"))
from learn import Model, linear_probe

torch.set_num_threads(2)


def inputs(data):
    clips = data["clips"]
    frames = torch.from_numpy(clips.reshape(-1, *clips.shape[-3:])).permute(0, 3, 1, 2)
    x = torch.cat(
        [F.adaptive_avg_pool2d(t.float() / 255, (20, 30)) for t in frames.split(128)]
    )
    img = (x - torch.tensor([236, 233, 224])[None, :, None, None] / 255).reshape(
        *clips.shape[:3], -1
    )
    # Use the latest visible tip if the final pixel is occluded or clipped.
    rgb = clips[:, 0].astype(np.int16)
    tip = (rgb[..., 1] - rgb[..., 2] > 12) & (rgb[..., 1] - rgb[..., 0] > 22)
    present = tip.any((-2, -1))
    assert present.any(1).all(), "No visible tip anywhere in sag clip"
    last = present.shape[1] - 1 - present[:, ::-1].argmax(1)
    mask = tip[np.arange(len(tip)), last]
    ys = np.indices(mask.shape[-2:])[0]
    sag = (mask * ys).sum((1, 2)) / mask.sum((1, 2))
    return img, torch.FloatTensor(sag[:, None])


def actions(menu):
    return torch.FloatTensor((menu - [0.02, 0.28, 0.65]) / [0.025, 0.34, 0.24])


def targets(outcome):
    error = np.clip(outcome[..., 4] / 0.045, 0, 1)
    return outcome[..., 0] - 0.15 * error


def stats(v, ids):
    # Success, final tip depth mm, vertical error relative to opening center mm, bypass.
    metrics = np.column_stack(
        [
            v[..., 0].mean(1),
            1000 * v[..., 1].mean(1),
            1000 * abs(v[..., 2]).mean(1),
            v[..., 3].mean(1),
        ]
    )
    return metrics, {
        k: metrics[mask].mean(0).tolist()
        for k, mask in [
            ("all", ids >= 0),
            ("held_combo", ids % 4 == 3),
            ("other_new", ids % 4 != 3),
        ]
    }


def run():
    s, e = [np.load(BANK / f"{part}.npz") for part in ("source", "transfer")]
    x, sg = inputs(s)
    xe, se = inputs(e)
    sm, ss = sg.mean(), sg.std().clamp(min=0.2)
    sg, se = (sg - sm) / ss, (se - sm) / ss
    poses = e["poses"]
    ids = e["ids"]
    rows = np.arange(len(ids))

    def idx_results(choice):
        return stats(poses[rows, :, choice], ids)

    result = {
        "metrics": ["success", "tip_x_mm", "abs_tip_y_mm", "bypass"],
        "methods": {},
        "readout_rigidity_friction": {},
    }
    vals = {}
    choices = {}
    train_q = targets(s["poses"]).mean(1)
    global_action = s["actions"][train_q.mean(0).argmax()]
    shared = []
    for i, p in zip(ids, e["props"]):
        shared.append(
            [execute(p, global_action, 7801 + (i // 4) * 3 + r)[0] for r in (0, 1)]
        )
    vals["fixed_source"], result["methods"]["fixed_source"] = stats(
        np.array(shared), ids
    )
    vals["tip_feedback"], result["methods"]["tip_feedback"] = stats(e["feedback"], ids)
    result["fixed_source_command"] = global_action.tolist()
    act, qa = actions(s["actions"]), actions(e["actions"])
    train_target = torch.FloatTensor(train_q)
    for mode in (
        "static",
        "sag_height",
        "pooled",
        "ordered",
        "shuffled",
        "endpoints",
        "brief",
        "brisk",
    ):
        for seed in (31, 67):
            torch.manual_seed(seed)
            enc = Model(mode)
            head = nn.Sequential(
                nn.Linear(11, 72),
                nn.GELU(),
                nn.Linear(72, 72),
                nn.GELU(),
                nn.Linear(72, 1),
            )
            opt = torch.optim.AdamW([*enc.parameters(), *head.parameters()], lr=0.0015)

            def code(frames, sag):
                return (
                    F.pad(sag, (0, 7)) if mode == "sag_height" else enc.encode(frames)
                )

            def pred(z, a):
                return head(
                    torch.cat(
                        [
                            z[:, None].expand(-1, len(a), -1),
                            a[None].expand(len(z), -1, -1),
                        ],
                        -1,
                    )
                ).squeeze(-1)

            for epoch in range(130):
                for j in torch.randperm(len(x)).split(27):
                    z = code(x[j], sg[j])
                    loss = F.mse_loss(pred(z, act), train_target[j])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                z, ze = code(x, sg), code(xe, se)
                key = f"{mode}-{seed}"

                def labels(idx):
                    return np.column_stack([idx % 4 >= 2, idx % 2 == 1])

                result["readout_rigidity_friction"][key] = linear_probe(
                    z.numpy(), ze.numpy(), labels(s["ids"]), labels(ids)
                )
                for name, flip in [
                    ("own", 0),
                    ("swap_rigidity", 2),
                    ("swap_friction", 1),
                ]:
                    idx = pred(ze[rows ^ flip], qa).argmax(-1).numpy()
                    k = key if not flip else key + "-" + name
                    vals[k], result["methods"][k] = idx_results(idx)
                    if not flip:
                        choices[k] = idx
    q = targets(poses)
    result["available_success"] = float(poses[..., 0].max(-1).mean())
    result["cross_repeat_reference_success"] = float(
        np.mean([poses[rows, 1 - r, q[:, r].argmax(-1), 0].mean() for r in (0, 1)])
    )
    rng = np.random.default_rng(45)
    sample = rng.integers(0, len(ids) // 4, (3000, len(ids) // 4))
    result["success_gain_intervals"] = {}
    for seed in (31, 67):
        for a, b in [
            ("pooled", "static"),
            ("ordered", "pooled"),
            ("pooled", "sag_height"),
            ("pooled", "tip_feedback"),
            ("pooled", "fixed_source"),
        ]:
            left = f"{a}-{seed}"
            right = f"{b}-{seed}" if f"{b}-{seed}" in vals else b
            diff = (vals[left][:, 0] - vals[right][:, 0]).reshape(-1, 4).mean(1)
            result["success_gain_intervals"][left + " minus " + right] = [
                float(diff.mean()),
                *np.percentile(diff[sample].mean(1), [2.5, 97.5]).tolist(),
            ]
    np.savez_compressed(BANK / "choices.npz", **choices)
    (D / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run()
