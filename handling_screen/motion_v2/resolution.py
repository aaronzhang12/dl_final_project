"""Replay fixed selected actions at twice the evaluation integration rate."""

from upright import sim, D, np, object_at, A as CART
from coast import run, p, A as COAST
from score import losses, json


def main():
    p.connect(p.DIRECT)
    summary = {}
    for task in ("carton", "coast"):
        bank = np.load(D / ("drive.npz" if task == "carton" else "coast.npz"))
        picks = np.load(
            D
            / ("drive-laydown-choices.npz" if task == "carton" else "coast-choices.npz")
        )
        sub = range(0, len(bank["objects"]) - 160, 2)
        results = {}
        for mode in ("static31", "ordered31"):
            fine = []
            base = []
            metric = []
            prior = []
            for j in sub:
                idx = (
                    int(picks[mode][j]) if task == "carton" else int(picks[mode][j, 0])
                )
                obj = bank["objects"][160 + j]
                if task == "carton":
                    a = sim(
                        object_at(400 + j),
                        26201 + 7 * (400 + j),
                        "move",
                        CART[idx],
                        720,
                        compliant=True,
                    )[1]
                    b = bank["out"][160 + j, 0, idx]
                    key = "laydown"
                else:
                    a = run(obj, 50800 + ((160 + j) // 4) * 7, "coast", COAST[idx], 720)
                    b = bank["poses"][160 + j, 0, idx]
                    key = "coast"
                for v, store in ((a, metric), (b, prior)):
                    temp = np.array(v)[None, None, None, :]
                    c = losses(key, {"poses": temp, "out": temp, "objects": obj[None]})[
                        0
                    ]
                    store.append(float(c[0, 0, 0, 0]))
                fine.append(a)
                base.append(b)
            a = np.array(fine)
            b = np.array(base)
            dr = (
                abs(a[:, 0] - b[:, 0])
                if task == "carton"
                else np.linalg.norm(a[:, :2] - b[:, :2], axis=1) * 1000
            )
            results[mode] = {
                "count": len(fine),
                "original_mean_pose_mm": np.mean(prior),
                "finer_mean_pose_mm": np.mean(metric),
                "median_position_drift_mm": np.median(dr),
                "p95_position_drift_mm": np.percentile(dr, 95),
            }
            if task == "carton":
                results[mode]["tip_class_disagreement"] = np.mean(
                    (a[:, 1] > np.pi / 4) != (b[:, 1] > np.pi / 4)
                )
        summary[task] = results
    (D / "resolution.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
