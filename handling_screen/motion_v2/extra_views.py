from review import montage
from feeder import material, D, np
from scoop import sim as pour, A as SCOOP
from coast import run, p, A as COAST


def main():
    picks = np.load(D / "scoop-choices.npz")
    j = 144
    row = []
    for mode in ("shared", "static31", "ordered31"):
        a = SCOOP[picks[mode][0, 0]]
        frames, dose = pour(material(1000 + j), 70191 + 5 * j, a, 360, True)
        row.append(
            (
                mode + " scoop choice",
                frames,
                f"{a[0]} deg, {a[1]:.2f} s | retained {dose:.0%}",
            )
        )
    montage(
        [row],
        D / "scoop.gif",
        "Scoop transfer. Grains must finish inside the green receiver.",
    )
    p.connect(p.DIRECT)
    bank = np.load(D / "coast.npz")
    picks = np.load(D / "coast-choices.npz")
    rows = []
    for j in (0, 2):
        obj = bank["objects"][160 + j]
        row = [
            (
                "Tray probe",
                bank["clips"][160 + j, 1],
                f"Friction {obj[5]:.2f}; same outer box",
            )
        ]
        for mode in ("shared", "ordered31"):
            idx = picks[mode][j, 1]
            action = COAST[idx]
            frames = run(
                obj, 50800 + ((160 + j) // 4) * 7, "coast", action, 360, capture=True
            )
            out = bank["poses"][160 + j, 0, idx]
            miss = np.linalg.norm(out[:2] * 1000 - [105, 15])
            row.append(
                (
                    mode + " stroke",
                    frames,
                    f"{action[1] * 1000:.0f} mm reach | miss {miss:.0f} mm",
                )
            )
        rows.append(row)
    montage(
        rows,
        D / "coast.gif",
        "Fingertip withdraws before the goal. Objects continue moving after release.",
    )


if __name__ == "__main__":
    main()
