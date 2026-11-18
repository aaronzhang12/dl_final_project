from upright import D, sim, np, object_at, A
from two_stage import A as TWO


def main():
    clips = []
    single = []
    double = []
    objects = []
    for j in [*range(160), *range(400, 520)]:
        rate = 240 if j < 160 else 360
        obj = object_at(j)
        objects.append(obj)
        clips.append(
            [
                sim(obj, 1902 + 9 * j, mode, rate=rate, compliant=True)[0]
                for mode in ("nudge", "rock")
            ]
        )
        single.append(
            [
                [
                    sim(obj, 26201 + 7 * j + r, "move", a, rate, compliant=True)[1]
                    for a in A
                ]
                for r in range(2)
            ]
        )
        double.append(
            [
                [
                    sim(
                        obj,
                        26201 + 7 * j + r,
                        "move",
                        (height, stroke, 0.20),
                        rate,
                        finish=finish,
                        compliant=True,
                    )[1]
                    for height, stroke, finish in TWO
                ]
                for r in range(2)
            ]
        )
        if j % 40 == 39:
            print(j + 1, flush=True)
    for name, out in [("drive", single), ("drive-two", double)]:
        np.savez_compressed(D / (name + ".npz"), clips=clips, out=out, objects=objects)


if __name__ == "__main__":
    main()
