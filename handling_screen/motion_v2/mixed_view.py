"""Compare typical video benefit and a counterexample in the continuous-property bank."""

from review import montage
from mixed import D, p, np, run, menu
from unseen import GOALS


def main():
    p.connect(p.DIRECT)
    bank = np.load(D / "mixed-fresh.npz")
    choices = np.load(D / "mixed-transfer-choices.npz")
    n = len(bank["objects"])
    gi = 1
    goal = GOALS[gi]
    err = {}
    for mode in ("static", "ordered"):
        ix = choices[mode + "31_matched"][:, gi]
        pose = bank["poses"][np.arange(n), 0, ix]
        err[mode] = np.linalg.norm(pose[:, :2] * 1000 - goal[:2], axis=1)
    gain = err["static"] - err["ordered"]
    # Use one beneficial and one adverse case nearest the respective quartiles.
    rows = []
    for label, q in [("Upper quartile", 75), ("Lower quartile", 25)]:
        viable = np.flatnonzero(abs(gain) > 1)
        j = viable[np.argmin(abs(gain[viable] - np.percentile(gain, q)))]
        obj = bank["objects"][j]
        row = [
            (
                "Object " + str(1000 + j) + " | probe",
                bank["clips"][j, 0],
                f"{label} of position gain",
            )
        ]
        for mode in ("static", "ordered"):
            idx = choices[mode + "31_matched"][j, gi]
            family, offset, stroke, dur = menu(True)[idx]
            frames = run(
                obj,
                294723 + (1000 + j) * 9,
                family,
                (offset, stroke, dur),
                360,
                capture=True,
            )
            row.append(
                (
                    mode + " | " + family,
                    frames,
                    f"{stroke * 1000:.0f} mm stroke | miss {err[mode][j]:.0f} mm",
                )
            )
        rows.append(row)
    montage(
        rows,
        D / "mixed.gif",
        "Mixed dynamics. Both policies aim 90 mm forward and 20 mm sideways.",
    )


if __name__ == "__main__":
    main()
