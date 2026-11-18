"""Test frozen recipe selectors on a published-property distribution chosen externally."""

from concurrent.futures import ProcessPoolExecutor
import json
import sys
import numpy as np
from sheet import execute, camera, BANK, D


def stock_rows():
    # Table 2 of Pyr'yev et al. 2024. D in mN m, grammage in g/m² and caliper in µm.
    boards = [
        ("Mirabell 400", 400, 565, 60.9, 24.4),
        ("Mirabell 320", 320, 435, 31.8, 13.3),
        ("Kromopak 300", 300, 430, 34.3, 14.3),
        ("Kromopak 275", 275, 395, 29.0, 12.0),
        ("Korsnas Carry", 400, 585, 113.0, 55.3),
        ("Korsnas Light", 290, 420, 41.9, 21.2),
    ]
    rows = []
    for name, g, t, md, cd in boards:
        rows.append((name, "reported_D", g, t, md * 1e-3, cd * 1e-3))
    # Tables 1 and 3 of Yokoyama et al. 2007. Estimate bending D from tensile
    # modulus using a homogeneous beam approximation, especially uncertain for laminates.
    for name, g, t, md, cd in [
        ("Copy paper", 65, 85, 6.82, 3.16),
        ("Sack paper", 85, 125, 7.32, 2.68),
        ("Seven-ply board", 430, 700, 5.0, 1.42),
    ]:
        convert = (t * 1e-6) ** 3 / 12 * 1e9
        rows.append((name, "E_times_I", g, t, md * convert, cd * convert))
    return rows


def one(arg):
    i, props, t, menu = arg
    extra = np.vstack([menu, [0, 0, 0.65]])
    clips = []
    for j, kind in enumerate(("sag", "flick")):
        _, fr = execute(
            props,
            [0, 0, 0.65],
            50111 + j,
            probe=kind,
            rate=3600,
            thickness=t,
            capture=True,
        )
        clips.append([camera(f) for f in fr])
    poses = []
    for r in (0, 1):
        poses.append(
            [execute(props, a, 90001 + r, rate=3600, thickness=t)[0] for a in extra]
        )
    # Same index on every stock gives a prespecified high-resolution check.
    hi = execute(props, extra[9], 90001, rate=7200, thickness=t)[0]
    return clips, poses, hi


def collect():
    props = []
    t = []
    names = []
    for name, origin, g, thick, md, cd in stock_rows():
        for orientation, d in [("MD", md), ("CD", cd)]:
            for mu in (0.2, 0.7):
                width = 0.1
                props.append([0.10, g * 0.001 * width, 1.0, 0.0, d * width, mu])
                t.append(thick * 1e-6)
                names.append(f"{name} | {orientation} | {mu}")
    menu = np.load(BANK / "source.npz")["actions"]
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = list(
            pool.map(one, [(i, p, h, menu) for i, (p, h) in enumerate(zip(props, t))])
        )
    clips, poses, hi = zip(*rows)
    np.savez_compressed(
        BANK / "published.npz",
        clips=clips,
        poses=poses,
        hi=hi,
        names=names,
        props=props,
    )


def evaluate(augmented=False):
    suffix = "-flat" if augmented else ""
    import torch
    from torch import nn
    from torch.nn import functional as F
    from evaluate import Model, inputs, targets

    data = np.load(BANK / "published.npz")
    src = np.load(BANK / "source.npz")
    x, sag = inputs(data)
    p = data["poses"]
    n = len(p)
    row = np.arange(n)
    out = {}

    def score(key, idx):
        hits = p[row, :, idx, 0].mean(1)
        out[key] = {
            "all": hits.mean(),
            "six_reported_board_grades": hits[:24].mean(),
            "copy_paper": hits[24:28].mean(),
            "sack_paper": hits[28:32].mean(),
            "seven_ply": hits[32:].mean(),
            "per_stock_and_direction": hits.reshape(-1, 2).mean(1).tolist(),
        }

    q = targets(src["poses"]).mean(1)
    score("fixed_source", np.full(n, q.mean(0).argmax()))
    score("flat_centerline", np.full(n, 28))
    for mode in ("static", "sag_height", "pooled", "ordered"):
        for seed in (31, 67):
            ck = torch.load(
                BANK / f"recipe{suffix}-{mode}-{seed}.pt", weights_only=True
            )
            enc = Model(mode)
            enc.load_state_dict(ck["encoder"])
            head = nn.Sequential(
                nn.Linear(8, 64), nn.GELU(), nn.Linear(64, 29 if augmented else 28)
            )
            head.load_state_dict(ck["head"])
            with torch.no_grad():
                z = (
                    F.pad((sag - ck["sag_mean"]) / ck["sag_sd"], (0, 7))
                    if mode == "sag_height"
                    else enc.encode(x)
                )
                idx = head(z).argmax(-1).numpy()
            score(f"{mode}-{seed}", idx)
    out["library_any_success"] = float(p[:, :, :28, 0].max(-1).mean())
    out["library_plus_flat_any_success"] = float(p[:, :, :, 0].max(-1).mean())
    out["tested_names"] = data["names"].tolist()
    out["3600_7200_hz_check"] = {
        "count": n,
        "success_changes": int(sum(p[:, 0, 9, 0] != data["hi"][:, 0])),
        "max_tip_mm": float(
            np.linalg.norm(p[:, 0, 9, 1:3] - data["hi"][:, 1:3], axis=1).max() * 1000
        ),
    }
    (D / f"published{suffix}.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    {"collect": collect, "score": evaluate, "score-flat": lambda: evaluate(True)}[
        sys.argv[1]
    ]()
