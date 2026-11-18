from upright import sim, object_at, np, D
from itertools import product

A = list(product((0.60, 0.85), (45.0, 80.0), (90.0, 120.0, 145.0)))


def main():
    out = []
    objects = []
    for j in [*range(160), *range(400, 520)]:
        obj = object_at(j)
        objects.append(obj)
        out.append(
            [
                [
                    sim(
                        obj,
                        26201 + 7 * j + r,
                        "move",
                        (height, stroke, 0.20),
                        240 if j < 160 else 360,
                        finish=finish,
                    )[1]
                    for height, stroke, finish in A
                ]
                for r in range(2)
            ]
        )
    src = np.load(D / "upright.npz")
    test = np.load(D / "upright-fresh.npz")
    np.savez_compressed(
        D / "two-stage.npz",
        objects=objects,
        out=out,
        clips=np.concatenate([src["clips"][:160], test["clips"]]),
    )


if __name__ == "__main__":
    main()
