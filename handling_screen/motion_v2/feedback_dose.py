"""Select a load-cell policy on source batches; apply it to fresh packings."""

from feeder import sim, material, np, D
from itertools import product
import json

programs = list(product((0, 7600), (0, 0.10, 0.20)))


def main():
    ids = [*range(40), *range(144, 224)]
    results = []
    for j in ids:
        rate = 240 if j < 144 else 360
        results.append(
            [
                [
                    [
                        sim(
                            material(1000 + j),
                            91520 + 7 * j + r,
                            "dose",
                            27,
                            rate,
                            program=(0.72, shake, goal - lead),
                        )[1]
                        for shake, lead in programs
                    ]
                    for goal in (0.40, 0.70)
                ]
                for r in range(2)
            ]
        )
    vals = np.array(results)
    cost = 100 * abs(vals - np.array([0.4, 0.7])[None, None, :, None])
    best = cost[:40].mean((0, 1)).argmin(-1)
    actual = cost[40:][:, :, np.arange(2), best]
    d = np.load(D / "feeder.npz")
    open_cost = 100 * abs(
        d["out"][144:, :2, None, :] - np.array([0.40, 0.70])[None, None, :, None]
    )
    out = {}
    for name, choice in np.load(D / "feeder-choices.npz").items():
        evals = np.take_along_axis(open_cost, choice[:, None, :, None], axis=-1)[..., 0]
        out[name] = float(evals.mean())
    report = {
        "source_settings": 40,
        "test_settings": 80,
        "repeats": 2,
        "chosen": [programs[i] for i in best],
        "feedback_mae_pp": actual.mean(),
        "feedback_per_goal": actual.mean((0, 1)).tolist(),
        "matched_open_loop": out,
    }
    (D / "feedback-dose.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
