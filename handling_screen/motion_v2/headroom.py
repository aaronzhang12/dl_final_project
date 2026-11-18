"""Can four objects with the same visible exterior share a push? Select on the opposite repeat."""

from unseen import GOALS, np, D, json


def main():
    out = {}
    for name in ("parking-transfer", "mixed-fresh"):
        bank = np.load(D / (name + ".npz"))
        obj = bank["objects"]
        pose = bank["poses"]
        n = len(obj)
        fam = obj[:, 0, None, None]
        factor = np.where(fam == 0, 2, 1)
        cost = []
        for x, y, yaw in GOALS:
            xy = np.linalg.norm(pose[..., :2] * 1000 - [x, y], axis=-1)
            d = np.angle(np.exp(1j * factor * (pose[..., 2] - yaw))) / factor
            angular = (
                2000 * obj[:, 1, None, None] * np.isin(fam, [0, 3, 4]) * np.sin(d / 2)
            )
            cost.append(np.hypot(xy, angular))
        cost = np.stack(cost, axis=2)
        group = cost.reshape(n // 4, 4, *cost.shape[1:])
        common = group.mean(1)[:, ::-1].argmin(-1)
        common = np.repeat(common[:, None], 4, axis=1).reshape(n, 2, 4)
        specific = cost[:, ::-1].argmin(-1)
        baseline = np.take_along_axis(cost, common[..., None], -1)[..., 0]
        personal = np.take_along_axis(cost, specific[..., None], -1)[..., 0]
        gain = (baseline - personal).mean((1, 2))
        group_gain = gain.reshape(-1, 4).mean(1)
        out[name] = {
            "geometry_specific_mm": baseline.mean(),
            "object_specific_mm": personal.mean(),
            "median_gain_mm": np.median(gain),
            "fraction_gain_over_5mm": np.mean(gain > 5),
            "gain_ci": np.percentile(
                np.random.default_rng(833)
                .choice(group_gain, (6000, len(group_gain)))
                .mean(1),
                [2.5, 97.5],
            ).tolist(),
        }
    (D / "headroom.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
