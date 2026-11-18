"""Illustrations made from the actual evaluated rollouts, with diagnostic overlays."""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from upright import sim as carton_sim, object_at, A as CART
from two_stage import A as TWO
from feeder import material, sim as grain_sim, A as GATE
from parking import run, p, np, D
from collect import VIEW, PROJ
from unseen import GOALS, NEW


def montage(rows, path, heading):
    cw, ch = 240, 176
    font = (
        ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14)
        if Path("/System/Library/Fonts/Helvetica.ttc").exists()
        else ImageFont.load_default()
    )
    out = []
    for i in range(12):
        sheet = Image.new(
            "RGB", (cw * len(rows[0]), 32 + ch * len(rows)), (250, 249, 246)
        )
        draw = ImageDraw.Draw(sheet)
        draw.text((10, 7), heading, font=font, fill="black")
        for ri, row in enumerate(rows):
            for ci, (title, movie, caption) in enumerate(row):
                x, y = cw * ci, 32 + ri * ch
                draw.text((x + 7, y + 1), title, font=font, fill="black")
                im = Image.fromarray(movie[round(i * (len(movie) - 1) / 11)])
                im.thumbnail((cw - 8, ch - 48))
                if im.width < 120:
                    im = im.resize((124, 124))
                sheet.paste(im, (x + (cw - im.width) // 2, y + 23))
                draw.text((x + 6, y + ch - 24), caption, font=font, fill="black")
        out.append(sheet)
    out[0].save(
        path, save_all=True, append_images=out[1:], duration=[120] * 11 + [1100], loop=0
    )


def parking():
    p.connect(p.DIRECT)
    bank = np.load(D / "parking-transfer.npz")
    pick = np.load(D / "transfer-choices.npz")
    gi = 1
    goal = GOALS[gi]
    rows = []
    j = next(
        i
        for i in range(0, 120, 4)
        if bank["objects"][i, 0] == 0
        and pick["ordered31_matched"][i, gi] != pick["ordered31_matched"][i + 1, gi]
    )
    for i in (j, j + 1):
        obj = bank["objects"][i]
        row = [("Diagnostic nudge", bank["clips"][i, 0], f"Matched box {i - j + 1}")]
        seed = 41000 + 7 * (800 + i)
        for mode, title in [("static", "Static choice"), ("ordered", "Probe choice")]:
            index = pick[mode + "31_matched"][i, gi]
            a = NEW[index]
            frames, origin, yaw = run(
                obj, seed, "parking", a, 360, capture=True, capture_origin=True
            )
            q = np.array(
                [origin[0] + goal[0] / 1000, origin[1] + goal[1] / 1000, origin[2], 1.0]
            )
            mat = np.array(PROJ).reshape(4, 4).T @ np.array(VIEW).reshape(4, 4).T

            def project(point):
                clip = mat @ point
                return tuple(
                    np.rint(
                        [32 * (1 + clip[0] / clip[3]), 32 * (1 - clip[1] / clip[3])]
                    ).astype(int)
                )

            gx, gy = project(q)
            end = project(
                q
                + np.array(
                    [0.025 * np.cos(yaw + goal[2]), 0.025 * np.sin(yaw + goal[2]), 0, 0]
                )
            )
            for t, f in enumerate(frames):
                im = Image.fromarray(f)
                d = ImageDraw.Draw(im)
                d.ellipse((gx - 2, gy - 2, gx + 2, gy + 2), outline="red")
                d.line([(gx, gy), end], fill="red")
                frames[t] = np.array(im)
            pose = bank["poses"][i, 0, index]
            err = np.linalg.norm(pose[:2] * 1000 - goal[:2])
            row.append(
                (title, frames, f"Offset {a[0] * 1000:+.0f} mm | miss {err:.0f} mm")
            )
        rows.append(row)
    montage(
        rows,
        D / "parking.gif",
        "Same exterior, opposite ballast. Red marks the requested center and heading.",
    )


def cartons():
    j = 0
    obj = object_at(400 + j)
    rows = []
    for name, actions in [("drive", CART), ("drive-two", TWO)]:
        picks = np.load(D / (name + "-laydown-choices.npz"))
        row = []
        for mode in ("shared", "static31", "ordered31"):
            a = actions[picks[mode][j]]
            action = a if name == "drive" else (a[0], a[1], 0.20)
            frames, pose = carton_sim(
                obj,
                26201 + 7 * (400 + j),
                "move",
                action,
                360,
                True,
                None if name == "drive" else a[2],
                True,
            )
            row.append(
                (
                    mode.replace("31", "")
                    + " | "
                    + ("one stroke" if name == "drive" else "two strokes"),
                    frames,
                    f"End {pose[0]:.0f} mm | tilt {np.rad2deg(pose[1]):.0f} deg",
                )
            )
        rows.append(row)
    montage(
        rows,
        D / "carton.gif",
        "Lay the carton on its side. Goal center 120 mm, marked in red; goal tilt 90 degrees.",
    )


def grain():
    pics = np.load(D / "feeder.npz")["clips"]
    j = 144
    mat = material(1000 + j)
    picks = np.load(D / "feeder-choices.npz")
    rows = [
        [
            (name, pics[j, i], "Independent closed-gate packing")
            for i, name in enumerate(("Short tap", "Rock", "Rake through bed"))
        ]
    ]
    row = []
    for name in ("shared", "static31", "ordered31"):
        a = GATE[picks[name][0, 0]]
        frames, dose = grain_sim(mat, 91520 + 7 * j, "dose", 27, 360, True, a)
        row.append(
            (
                name.replace("31", "") + " gate choice",
                frames,
                f"40% requested | {dose:.0%} delivered",
            )
        )
    montage(
        rows + [row],
        D / "feeder.gif",
        "Three probes on the same grain setting, followed by fresh simulated doses.",
    )


if __name__ == "__main__":
    parking()
    cartons()
    grain()
