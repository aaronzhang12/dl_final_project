"""Matched material-map tests on empty objects, including independent probe resets."""

import json
import numpy as np
import torch

from assets import D, BANK
from learn import prepare, metric, evaluate, training_target, fit_selector, pick_actions
from pads import FIRST_NEW, jobs


def main():
    x, tr, ids, poses, src = prepare("pads")
    test = ~src
    eid = ids[test]
    labels = np.concatenate(
        [np.load(BANK / f"pads-{s}-{v}.npz")["traits"] for s, v in jobs()]
    )
    novel = eid[:, 0] >= FIRST_NEW
    masks = {
        "familiar": ~novel,
        "unseen": novel,
        **{f"scan-{s}": eid[:, 0] == s for s in np.unique(eid[novel, 0])},
    }

    def summarize(v):
        return {k: v[m].mean(0).tolist() for k, m in masks.items()}

    ec, es = metric(poses[test])
    sc, _ = metric(poses[src])
    y = training_target(poses[src])
    picks = {"shared": np.tile(sc.mean((0, 1)).argmin(-1), (len(eid), 1))}
    vals = {"shared": evaluate(ec, es, picks["shared"])}

    def other_repeat(table):
        pick = table[:, ::-1].argmin(-1)[..., None]
        return np.stack(
            [np.take_along_axis(v, pick, -1)[..., 0].mean((1, 2)) for v in (ec, es)], -1
        )

    vals["known_layout"] = other_repeat(ec)
    vals["known_exterior"] = other_repeat(
        np.repeat(ec.reshape(-1, 9, *ec.shape[1:]).mean(1), 9, axis=0)
    )
    result = {
        "metrics": ["pose_cost_mm", "success_fraction"],
        "paired": {},
        "swaps": {},
        "gradient_readouts": {},
    }
    for name in (
        "static",
        "endpoints",
        "tracked",
        "pooled",
        "ordered",
        "shuffled",
        "phase",
        "phase_shuffled",
        "local",
        "local_pooled",
        "local_shuffled",
        "nudge_only",
        "jog_only",
    ):
        mode = "ordered" if name.endswith("only") else name
        inputs = tr if mode == "tracked" else x
        if name.endswith("only"):
            ix = 0 if name == "nudge_only" else 1
            inputs = inputs[:, [ix, ix]]
        for seed in (31, 67):
            key = f"{name}-{seed}"
            model = fit_selector(mode, seed, inputs[src], y)
            with torch.no_grad():

                def embed(samples):
                    return torch.cat([model.encode(b) for b in samples.split(64)])

                z, ze = embed(inputs[src]), embed(inputs[test])
                pred = model.head(ze).reshape(-1, 24, 4)
                if "shuffled" in mode:
                    more = [
                        model.head(embed(inputs[test])).reshape(-1, 24, 4)
                        for _ in range(7)
                    ]
                    pred = torch.stack([pred] + more).mean(0)
            picks[key] = pick_actions(pred.numpy())
            vals[key] = evaluate(ec, es, picks[key])
            loc = eid[:, 4]
            opposite = np.where(loc == 0, 0, 1 + (loc - 1 + 4) % 8)
            swap = np.arange(len(eid)) - loc + opposite
            mismatch = evaluate(ec, es, picks[key][swap]) - vals[key]
            result["swaps"][key] = {
                k: mismatch[m & (loc > 0)].mean(0).tolist() for k, m in masks.items()
            }
            a, b = z.numpy(), ze.numpy()
            sd = a.std(0).clip(0.001)
            b = (b - a.mean(0)) / sd
            a = (a - a.mean(0)) / sd
            coef = np.linalg.solve(a.T @ a + np.eye(8), a.T @ labels[src])
            pred_axis = b @ coef
            truth = labels[test]
            cos = (pred_axis * truth).sum(1) / (
                np.linalg.norm(pred_axis, axis=1) * np.linalg.norm(truth, axis=1)
            ).clip(1e-9)
            err = np.rad2deg(np.arccos(cos.clip(-1, 1)))
            result["gradient_readouts"][key] = {
                k: float(np.median(err[m & (loc > 0)])) for k, m in masks.items()
            }
            print(key, summarize(vals[key])["unseen"], flush=True)
    for seed in (31, 67):
        for a, b in [
            ("pooled", "ordered"),
            ("shuffled", "ordered"),
            ("phase_shuffled", "phase"),
            ("local_pooled", "local"),
            ("local_shuffled", "local"),
            ("static", "ordered"),
            ("tracked", "ordered"),
        ]:
            result["paired"][f"{a}_minus_{b}-{seed}"] = summarize(
                vals[f"{a}-{seed}"] - vals[f"{b}-{seed}"]
            )
    result["selectors"] = {key: summarize(v) for key, v in vals.items()}
    (D / "pad-results.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(BANK / "pad-choices.npz", ids=eid, **picks)


if __name__ == "__main__":
    main()
