"""Compare order at fixed friction, with the same menu, two seeds and fresh scans."""

import json
import numpy as np
import torch

from assets import D, BANK
from learn import prepare, metric, evaluate, fit_selector, training_target, pick_actions


def run():
    x, track, ids, p, src = prepare("fixed")
    test = ~src
    eid = ids[test]
    masks = {
        "all": np.ones(len(eid), bool),
        "empty": eid[:, 4] == 0,
        "bonded": eid[:, 4] == 1,
        "free": np.isin(eid[:, 4], [2, 3]),
        "mounted": eid[:, 4] >= 4,
    }
    masks.update({str(scan): eid[:, 0] == scan for scan in np.unique(eid[:, 0])})

    def summarize(values):
        return {name: values[take].mean(0).tolist() for name, take in masks.items()}

    src_pose = p[src]
    y = training_target(src_pose)
    ec, es = metric(p[test])
    sc, _ = metric(src_pose)
    shared = sc.mean((0, 1)).argmin(-1)
    picks = {"shared": np.tile(shared, (len(eid), 1))}
    values = {"shared": evaluate(ec, es, picks["shared"])}
    other = ec[:, ::-1].argmin(-1)[..., None]
    values["other_repeat"] = np.stack(
        [np.take_along_axis(v, other, -1)[..., 0].mean((1, 2)) for v in (ec, es)], -1
    )
    report = {
        "metrics": ["pose_cost_mm", "success_fraction"],
        "selectors": {},
        "paired": {},
        "swaps": {},
    }
    for pair, ix in [("nudge-jog", [0, 1]), ("tap-jog", [2, 1])]:
        for mode in (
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
        ):
            inputs = (
                track.reshape(len(x), 3, -1)[:, ix].flatten(1)
                if mode == "tracked"
                else x[:, ix]
            )
            train, obs = inputs[src], inputs[test]
            for seed in (31, 67):
                model = fit_selector(mode, seed, train, y)
                with torch.no_grad():
                    pred = (
                        torch.stack(
                            [
                                torch.cat([model(b) for b in obs.split(64)])
                                for _ in range(8 if "shuffled" in mode else 1)
                            ]
                        )
                        .mean(0)
                        .numpy()
                    )
                key = f"{pair}-{mode}-{seed}"
                picks[key] = pick_actions(pred)
                values[key] = evaluate(ec, es, picks[key])
                if mode in ("pooled", "ordered", "local", "phase"):
                    own = np.arange(len(eid))

                    def swap(idx, mask):
                        wrong = (
                            evaluate(ec, es, picks[key][np.where(mask, idx, own)])
                            - values[key]
                        )
                        return wrong[mask].mean(0).tolist()

                    mounted = eid[:, 4] >= 4
                    report["swaps"][key] = {
                        "contact_stiffness": swap(own ^ 8, own >= 0),
                        "contact_stiffness_empty": swap(own ^ 8, eid[:, 4] == 0),
                        "mount_stiffness": swap(own ^ 2, mounted),
                        "mount_damping": swap(own ^ 1, mounted),
                        "free_shape": swap(own ^ 1, np.isin(eid[:, 4], [2, 3])),
                        "empty_bonded": swap(own ^ 1, eid[:, 4] < 2),
                    }
                print(key, summarize(values[key])["all"], flush=True)
        for seed in (31, 67):
            for a, b in [
                ("pooled", "ordered"),
                ("shuffled", "ordered"),
                ("phase_shuffled", "phase"),
                ("local_pooled", "local"),
                ("local_shuffled", "local"),
            ]:
                report["paired"][f"{pair}-{a}_minus_{b}-{seed}"] = summarize(
                    values[f"{pair}-{a}-{seed}"] - values[f"{pair}-{b}-{seed}"]
                )
    report["selectors"] = {k: summarize(v) for k, v in values.items()}
    np.savez_compressed(BANK / "fixed-choices.npz", ids=eid, **picks)
    (D / "fixed-results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run()
