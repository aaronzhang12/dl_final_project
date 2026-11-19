"""Check the geometry-dependent coverage of the one-sided command library on new scans."""

from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from bench import BANK, D, setup, run
from transfer_bank import ACTIONS
from new_shapes import register, NAMES


def simulate(i):
    register()
    path = BANK / f"sides-{i:02}.npz"
    if path.exists():
        return
    front = np.load(BANK / f"fresh-{i:02}.npz")["poses"]
    rows = []
    for j in range(8):
        case = setup(i, 40 + j)
        repeats = []
        for r in (0, 1):
            seed = 241331 + 100 * i + 2 * (40 + j) + r
            repeats.append(
                [front[j, r]]
                + [
                    [run(case, cmd, seed, side=s)[0] for cmd in ACTIONS]
                    for s in (1, 2, 3)
                ]
            )
        rows.append(repeats)
    np.savez_compressed(path, poses=np.array(rows))


def report():
    from evaluation import cost

    p = np.concatenate(
        [np.load(BANK / f"sides-{i:02}.npz")["poses"] for i in range(19, 27)]
    )
    n, r, s, a, _ = p.shape
    c, ok = cost(p.reshape(n, r, s * a, 3))
    side, action = np.indices((s, a))
    res = {}
    for name, mask in [
        ("original_48", side == 0),
        ("balanced_48", side == action % 4),
        ("all_192", side >= 0),
    ]:
        ix = np.where(mask.ravel(), c[:, ::-1], np.inf).argmin(-1)[..., None]
        v = np.stack(
            [np.take_along_axis(x, ix, -1)[..., 0].mean((1, 2)) for x in (c, ok)],
            axis=-1,
        )
        res[name] = dict(
            mean=v.mean(0).tolist(), by_shape=v.reshape(8, 8, 2).mean(1).tolist()
        )
    (D / "reachability.json").write_text(
        json.dumps(
            dict(shapes=NAMES, metrics=["cost_mm", "success_fraction"], menus=res),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as ex:
        list(ex.map(simulate, range(19, 27)))
    report()
