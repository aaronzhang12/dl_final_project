from pathlib import Path
import sys
from itertools import product

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from granular import sim, material, np

D = Path(__file__).resolve().parent
A = list(product((0.10, 0.28, 0.52, 0.72), (0, 7600)))


def main():
    clips = []
    outcomes = []
    for j in range(224):
        mat = material(1000 + j)
        rate = 240 if j < 144 else 360
        clips.append(
            [
                sim(mat, 24570 + 9 * j + r, t, 27, rate)[0]
                for r, t in enumerate(("tap", "rock", "rake"))
            ]
        )
        outcomes.append(
            [
                [sim(mat, 91520 + 7 * j + r, "dose", 27, rate, program=a)[1] for a in A]
                for r in range(4)
            ]
        )
        if j % 32 == 31:
            print(j + 1, flush=True)
    np.savez_compressed(D / "feeder.npz", clips=clips, out=outcomes)


if __name__ == "__main__":
    main()
