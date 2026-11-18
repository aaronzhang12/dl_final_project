"""Physics and simple camera controls for the short-reach dock."""

from score import losses, D, np, json
from confirm_carton import descriptors


def main():
    bank = np.load(D / "coast.npz")
    n = 160
    clips = bank["clips"]
    obj = bank["objects"]
    d = descriptors(clips).reshape(len(clips), 2, 6)
    geom = np.c_[np.eye(5)[obj[:, 0].astype(int)], obj[:, 1:4] * 1000]
    cost = losses("coast", bank)[0]
    train = cost[:n].mean(1)
    report = {}
    for name, f in [
        ("shape", geom),
        ("shape_and_slide", np.c_[geom, d[:, 1, 4]]),
        ("shape_and_visible_motion", np.c_[geom, d.reshape(len(clips), -1)]),
        ("shape_and_true_friction", np.c_[geom, obj[:, 5]]),
    ]:
        scale = np.maximum(0.05, f[:n].std(0))
        dis = (((f[n:, None] - f[None, :n]) / scale) ** 2).sum(-1)
        near = np.argsort(dis)[:, :8]
        idx = train[near].mean(1).argmin(-1)
        actual = np.take_along_axis(cost[n:], idx[:, None, :, None], axis=-1)[..., 0]
        report[name] = actual.mean()
    grouped = cost[n:].reshape(-1, 4, *cost.shape[1:])
    for name, bits in [
        ("oracle_geometry", 0),
        ("oracle_friction", 2),
        ("oracle_compliance", 1),
        ("oracle_both", 3),
    ]:
        vals = []
        for v in range(4):
            ids = np.where((np.arange(4) & bits) == (v & bits))[0]
            idx = grouped[:, ids].mean(1)[:, ::-1].argmin(-1)
            vals.append(np.take_along_axis(grouped[:, v], idx[..., None], -1).mean())
        report[name] = np.mean(vals)
    (D / "coast-controls.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
