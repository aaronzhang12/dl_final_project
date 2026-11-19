"""Extrapolation to eight new catalog meshes after freezing the study design."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from urllib.request import urlretrieve
import numpy as np
from bench import D, SHAPES
from assets import BANK as SCAN_BANK, build as make_scan
from transfer_bank import collect, ACTIONS

NAMES = (
    "033_spatula",
    "035_power_drill",
    "036_wood_block",
    "037_scissors",
    "038_padlock",
    "042_adjustable_wrench",
    "051_large_clamp",
    "052_extra_large_clamp",
)
CAT = D / "extra-shapes.json"


def assets():
    expected = (
        {a["name"]: a["sha256"] for a in json.loads(CAT.read_text())}
        if CAT.exists()
        else {}
    )
    for n in NAMES:
        p = SCAN_BANK / (n + ".tgz")
        if not p.exists():
            temp = p.with_suffix(".part")
            urlretrieve(
                f"https://ycb-benchmarks.s3.amazonaws.com/data/google/{n}_google_16k.tgz",
                temp,
            )
            if (
                n in expected
                and hashlib.sha256(temp.read_bytes()).hexdigest() != expected[n]
            ):
                raise ValueError(n)
            temp.replace(p)
        if n in expected and hashlib.sha256(p.read_bytes()).hexdigest() != expected[n]:
            raise ValueError(n)
    CAT.write_text(json.dumps([make_scan(n) for n in NAMES], indent=2) + "\n")


def register():
    if len(SHAPES) == 19:
        SHAPES.extend(json.loads(CAT.read_text()))
    assert tuple(a["name"] for a in SHAPES[19:]) == NAMES


def generate(i):
    register()
    collect(i)


def evaluate(domain="fresh"):
    from conditioned import fit, infer, pack
    from pixel_conditioned import dataset, moment_dataset
    from evaluation import cost, score

    register()
    report = {}
    for style, loader in [
        ("tracked", pack),
        ("pixel", dataset),
        ("moments", moment_dataset),
    ]:
        source = loader("general", range(19))
        target = loader(domain, range(19, 27))
        te = np.ones(len(target[-1]), dtype=bool)
        tr = np.ones(len(source[-1]), dtype=bool)
        _, _, _, p, _, ids = target
        c, ok = cost(p)
        vals = {}
        study = {}
        for seed in (31, 67):
            for mode in ("static", "endpoints", "pooled", "ordered", "shuffled"):
                model, mu, sd = fit(source, tr, mode, seed)
                pred = infer(model, mu, sd, target, te, ACTIONS)
                v = score(c, ok, cost(pred)[0].argmin(-1))
                xy = (
                    np.linalg.norm(pred[:, None, :, :2] - p[..., :2], axis=-1).mean(
                        (1, 2)
                    )
                    * 1000
                )
                by = np.array(
                    [
                        np.column_stack([v, xy])[ids[:, 0] == i].mean(0)
                        for i in range(19, 27)
                    ]
                )
                key = f"{mode}-{seed}"
                vals[key] = by
                study[key] = dict(mean=by.mean(0).tolist(), by_shape=by.tolist())
        rng = np.random.default_rng(51192)
        ix = rng.integers(8, size=(5000, 8))
        pairs = {}
        for a, b in [
            ("pooled", "static"),
            ("endpoints", "static"),
            ("ordered", "pooled"),
            ("ordered", "shuffled"),
        ]:
            z = np.mean([vals[f"{a}-{s}"] - vals[f"{b}-{s}"] for s in (31, 67)], axis=0)
            pairs[a + "_minus_" + b] = dict(
                mean=z.mean(0).tolist(),
                object_bootstrap_95=np.percentile(
                    z[ix].mean(1), [2.5, 97.5], axis=0
                ).tolist(),
            )
        report[style] = dict(selectors=study, paired=pairs)
    idx = c[:, ::-1].argmin(-1)[..., None]
    best = np.stack(
        [np.take_along_axis(v, idx, -1)[..., 0].mean((1, 2)) for v in (c, ok)], -1
    )
    report.update(
        shapes=NAMES,
        opposite_repeat_oracle=best.mean(0).tolist(),
        metrics=["pose_cost_mm", "success_fraction", "xy_forecast_error_mm"],
    )
    (
        D / ("section-results.json" if domain == "section" else "extra-results.json")
    ).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["assets", "collect", "evaluate", "outline"])
    stage = parser.parse_args().stage
    if stage == "assets":
        assets()
    if stage == "collect":
        with ProcessPoolExecutor(max_workers=4) as pool:
            list(pool.map(generate, range(19, 27)))
    if stage in ("evaluate", "outline"):
        evaluate("section" if stage == "outline" else "fresh")
