"""Repeatability, matched counterfactuals and an integration-rate check."""

import json
import numpy as np
from bench import BANK, D, SHAPES, setup, run
from transfer_bank import ACTIONS
from evaluation import cost


def diff(a, b):
    return np.stack(
        [
            np.linalg.norm(a[..., :2] - b[..., :2], axis=-1) * 1000,
            np.abs(np.rad2deg(np.angle(np.exp(1j * (a[..., 2] - b[..., 2]))))),
        ],
        -1,
    )


def summaries(arr):
    flat = np.asarray(arr).reshape(-1, 2)
    return dict(
        mean=flat.mean(0).tolist(),
        median=np.median(flat, 0).tolist(),
        p90=np.percentile(flat, 90, axis=0).tolist(),
    )


def run_checks():
    matched = []
    time = []
    silent = []
    mass_effect = []
    base = []
    az = np.random.default_rng(819).choice(len(ACTIONS), 8, replace=False)
    for i in range(len(SHAPES)):
        f = np.load(BANK / f"fresh-{i:02}.npz")["poses"]
        base.extend(f)
        for j in (0, 3, 6):
            setting = setup(i, 40 + j)
            for a in az:
                seed = 241331 + 100 * i + 2 * (40 + j)
                coarse = f[j, 0, a]
                replay, _ = run(setting, ACTIONS[a], seed)
                fine, _ = run(setting, ACTIONS[a], seed, rate=480)
                finer, _ = run(setting, ACTIONS[a], seed, rate=960)
                heavier = (*setting[:4], 2 * setting[4], setting[5])
                heavy, _ = run(heavier, ACTIONS[a], seed)
                mass_effect.append(diff(coarse, heavy))
                silent.append(diff(coarse, replay))
                time.append([diff(coarse, fine), diff(fine, finer)])
        matched.extend(np.load(BANK / f"cross-{i:02}.npz")["poses"])
    p = np.array(matched)
    c, ok = cost(p)
    report = {
        "distance_yaw_units": ["mm", "degrees"],
        "fresh_same_command_perturbed_repeats": summaries(
            diff(np.array(base)[:, 0], np.array(base)[:, 1])
        ),
        "deterministic_replay_max": np.array(silent).max(0).tolist(),
        "rate_check_n": len(time),
        "double_total_mass_max_mm_degrees": np.max(mass_effect, axis=0).tolist(),
        "240_vs_480": summaries(np.array(time)[:, 0]),
        "480_vs_960": summaries(np.array(time)[:, 1]),
    }
    for flag, name in [(0, "matched"), (1, "other_table"), (2, "other_density")]:
        swapped = np.arange(len(p)) ^ flag
        dif = diff(p, p[swapped])
        ix = c[swapped, ::-1].argmin(-1)[..., None]
        vals = np.stack(
            [np.take_along_axis(v, ix, -1)[..., 0].mean((1, 2)) for v in (c, ok)], -1
        )
        report[name] = {
            "endpoint_shift": summaries(dif),
            "opposite_repeat_selector_cost_mm_success": vals.mean(0).tolist(),
        }
    (D / "physics-checks.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run_checks()
