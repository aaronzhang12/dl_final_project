"""Fresh stocks and a common source-tested recipe library."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sheet import BANK, D, execute, blanks, camera


def one(arg):
    p, g, menu = arg
    clips = []
    for j, protocol in enumerate(("sag", "flick")):
        _, fr = execute(
            p, [0, 0, 0.65], 45007 + g * 3 + j, probe=protocol, capture=True
        )
        clips.append([camera(f) for f in fr])
    poses = []
    for r in (0, 1):
        poses.append([execute(p, a, 7801 + g * 3 + r)[0] for a in menu])
    return clips, poses


def collect(friction_test=False):
    groups = np.arange(1101, 1125) if friction_test else np.arange(901, 925)
    ps, _ = blanks(groups)
    props = []
    for g, quartet in zip(groups, ps.reshape(-1, 4, 6)):
        rng = np.random.default_rng(g + 783)
        for rigidity in (
            quartet[0, 4],
            rng.uniform(0.00018, 0.00023),
            rng.uniform(0.00025, 0.00030),
            quartet[2, 4],
        ):
            for surface in range(2):
                p = quartet[surface].copy()
                p[4] = rigidity
                props.append(p)
    menu = np.load(BANK / "source.npz")["actions"]
    if friction_test:
        menu = np.vstack([menu, [0, 0, 0.65]])
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = list(
            pool.map(one, [(p, g, menu) for p, g in zip(props, np.repeat(groups, 8))])
        )
    clips, poses = zip(*rows)
    np.savez_compressed(
        BANK / ("friction-transfer.npz" if friction_test else "library.npz"),
        groups=np.repeat(groups, 8),
        props=props,
        clips=clips,
        poses=poses,
        actions=menu,
    )


def fit(augmented=False):
    suffix = "-flat" if augmented else ""
    import torch
    from torch import nn
    from torch.nn import functional as F
    from evaluate import inputs, Model, stats, targets

    s = np.load(BANK / "source.npz")
    e = np.load(BANK / "library.npz")
    x, sg = inputs(s)
    xe, se = inputs(e)
    m, sd = sg.mean(), sg.std().clamp(min=0.2)
    sg, se = (sg - m) / sd, (se - m) / sd

    def outcomes(bank, part):
        data = bank["poses"]
        if augmented:
            flat = np.load(BANK / f"{part}-geometry.npz")["flat"]
            data = np.concatenate([data, flat[:, :, None, :]], axis=2)
        return data

    q = torch.FloatTensor(targets(outcomes(s, "source")).mean(1))
    mid = np.isin(np.arange(len(xe)) % 8, [2, 3, 4, 5])
    p = outcomes(e, "library")
    vals = {}
    choices = {}

    def score(key, idx):
        actual = p[np.arange(len(idx)), :, idx]
        agg, _ = stats(actual, np.arange(len(idx)))
        vals[key] = agg
        choices[key] = idx

    fixed = np.full(len(xe), int(q.mean(0).argmax()))
    score("fixed_source", fixed)
    # Eight source neighbors, including ties. Same sag scalar as the neural control.
    distance = torch.cdist(se, sg)
    nearest = distance.argsort(1)[:, :8]
    score("sag_neighbors", q[nearest].mean(1).argmax(-1).numpy())
    for mode in ["static", "sag_height", "pooled", "ordered", "shuffled", "endpoints"]:
        for seed in (31, 67):
            torch.manual_seed(seed)
            enc = Model(mode)
            head = nn.Sequential(nn.Linear(8, 64), nn.GELU(), nn.Linear(64, q.shape[1]))
            opt = torch.optim.AdamW([*head.parameters(), *enc.parameters()], lr=0.0015)

            def encode(x, sag):
                return F.pad(sag, (0, 7)) if mode == "sag_height" else enc.encode(x)

            for epoch in range(130):
                for j in torch.randperm(len(x)).split(27):
                    z = encode(x[j], sg[j])
                    pred = head(z)
                    loss = F.mse_loss(pred, q[j])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            if mode in ("static", "sag_height", "pooled", "ordered"):
                torch.save(
                    {
                        "encoder": enc.state_dict(),
                        "head": head.state_dict(),
                        "sag_mean": m,
                        "sag_sd": sd,
                    },
                    BANK / f"recipe{suffix}-{mode}-{seed}.pt",
                )
            with torch.no_grad():
                ze = encode(xe, se)
                for tag, flip in [
                    ("own", 0),
                    ("swap_friction", 1),
                    ("swap_rigidity", 6),
                ]:
                    idx = head(ze[np.arange(len(ze)) ^ flip]).argmax(-1).numpy()
                    key = f"{mode}-{seed}" if tag == "own" else f"{mode}-{seed}-{tag}"
                    score(key, idx)
    result = {
        "metrics": ["success", "tip_x_mm", "abs_tip_y_mm", "bypass"],
        "summary": {},
        "paired_success": {},
    }
    for key, val in vals.items():
        result["summary"][key] = {
            name: val[mask].mean(0).tolist()
            for name, mask in [
                ("all", mid | ~mid),
                ("new_middle", mid),
                ("source_range", ~mid),
            ]
        }
    rng = np.random.default_rng(87)
    samp = rng.integers(0, 24, (3000, 24))
    for seed in (31, 67):
        for a, b in [
            (f"pooled-{seed}", "fixed_source"),
            (f"pooled-{seed}", "sag_neighbors"),
            (f"ordered-{seed}", f"pooled-{seed}"),
            (f"pooled-{seed}", f"pooled-{seed}-swap_rigidity"),
        ]:
            d = (vals[a][:, 0] - vals[b][:, 0]).reshape(-1, 8).mean(1)
            result["paired_success"][a + " minus " + b] = [
                d.mean(),
                *np.percentile(d[samp].mean(1), [2.5, 97.5]),
            ]
    result["available_success"] = float(p[:, :, :, 0].max(-1).mean())
    np.savez_compressed(BANK / f"library{suffix}-choices.npz", **choices)
    (D / f"library{suffix}.json").write_text(json.dumps(result, indent=2) + "\n")


def replay(arg):
    p, g, cmd = arg
    seed = 7801 + 3 * g + 2
    return [execute(p, cmd, seed, feedback=fb)[0] for fb in (False, "pose")]


def feedback():
    e = np.load(BANK / "library.npz")
    choices = np.load(BANK / "library-choices.npz")
    mid = np.isin(np.arange(len(e["props"])) % 8, [2, 3, 4, 5])
    out = {}
    for key in [
        "flat_centerline",
        "fixed_source",
        "sag_neighbors",
        "static-31",
        "pooled-31",
        "ordered-31",
    ]:
        cmd = (
            np.tile([0, 0, 0.65], (len(mid), 1))
            if key == "flat_centerline"
            else e["actions"][choices[key]]
        )
        work = zip(e["props"], e["groups"], cmd)
        with ProcessPoolExecutor(max_workers=6) as pool:
            vals = np.array(list(pool.map(replay, work)))
        out[key] = {}
        for j, mode in enumerate(["open", "pose_servo"]):
            out[key][mode] = {
                s: float(vals[mask, j, 0].mean())
                for s, mask in [
                    ("all", mid | ~mid),
                    ("new_middle", mid),
                    ("source_range", ~mid),
                ]
            }
    (D / "feedback.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=["collect", "fit", "feedback", "fit-flat", "collect-friction"]
    )
    args = parser.parse_args()
    {
        "collect": collect,
        "fit": fit,
        "feedback": feedback,
        "fit-flat": lambda: fit(True),
        "collect-friction": lambda: collect(True),
    }[args.stage]()
