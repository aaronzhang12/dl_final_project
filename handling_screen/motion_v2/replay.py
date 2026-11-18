"""Execute selected trajectories again under new release and contact perturbations."""

from parking import D, A, run, p, np
from unseen import GOALS, NEW
import json


def error(obj, pose, goal):
    dx, dy, yaw = pose
    g = np.array(goal)
    xy = np.linalg.norm(1000 * np.array([dx, dy]) - g[:2])
    factor = 2 if obj[0] == 0 else 1
    angle = (
        abs(np.angle(np.exp(1j * factor * (yaw - g[2])))) / factor
        if obj[0] in (0, 3, 4)
        else 0
    )
    return [
        np.hypot(xy, 2000 * obj[1] * np.sin(angle / 2)),
        xy,
        float(xy <= 20 and angle <= np.deg2rad(20)),
    ]


def main():
    p.connect(p.DIRECT)
    # Select a lookahead on earlier objects and goals only.
    src = np.load(D / "parking.npz")["objects"][180:]
    orig = np.load(D / "parking-choices.npz")["static31"]
    horizons = (0, 0.05, 0.15, 0.3)
    dev = []
    for tau in horizons:
        dev.append(
            np.mean(
                [
                    error(
                        src[j],
                        run(
                            src[j],
                            73100 + j,
                            "parking",
                            A[orig[j, g]],
                            stop_x=0.105,
                            lookahead=tau,
                        ),
                        (105, side * 15, side * np.deg2rad(20)),
                    )[0]
                    for j in range(0, len(src), 3)
                    for g, side in enumerate((-1, 1))
                ]
            )
        )
    tau = horizons[int(np.argmin(dev))]
    objs = np.load(D / "parking-transfer.npz")["objects"]
    choices = np.load(D / "transfer-choices.npz")
    report = {}
    allcost = {}
    for mode in ("static", "pooled", "ordered", "tracked"):
        for brake in [False, True] if mode in ("static", "ordered") else [False]:
            name = mode + ("+brake" if brake else "")
            picks = choices[mode + "31_matched"]
            rows = []
            for j, obj in enumerate(objs):
                rows.append(
                    [
                        [
                            error(
                                obj,
                                run(
                                    obj,
                                    381400 + 9 * j + r,
                                    "parking",
                                    NEW[picks[j, g]],
                                    rate=360,
                                    stop_x=goal[0] / 1000 if brake else None,
                                    lookahead=tau,
                                ),
                                goal,
                            )
                            for g, goal in enumerate(GOALS)
                        ]
                        for r in (0, 1)
                    ]
                )
            arr = np.array(rows)
            allcost[name] = arr
            report[name] = {
                "pose_mm": arr[..., 0].mean(),
                "position_mm": arr[..., 1].mean(),
                "within_pose": arr[..., 2].mean(),
                "pose_by_shape": [
                    arr[objs[:, 0] == i, ..., 0].mean() for i in range(5)
                ],
            }
    for name, arr in allcost.items():
        d = (
            (allcost["static+brake"][..., 0] - arr[..., 0])
            .reshape(-1, 4, 2, 4)
            .mean((1, 2, 3))
        )
        report[name]["gain_ci_vs_static_brake"] = np.percentile(
            np.random.default_rng(241).choice(d, (4000, len(d))).mean(1), [2.5, 97.5]
        ).tolist()
    report["tuned_lookahead_seconds"] = tau
    (D / "replay.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
