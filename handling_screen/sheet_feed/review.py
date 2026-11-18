"""Render actual source-menu and selected feeds, and check solver sensitivity."""

import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sheet import D, BANK, GAP, JAW, execute


def font(size, bold=False):
    from pathlib import Path

    for p in [
        "/System/Library/Fonts/Supplemental/Arial" + (" Bold" if bold else "") + ".ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans"
        + ("-Bold" if bold else "")
        + ".ttf",
    ]:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size=size)


def draw_replays():
    e = np.load(BANK / "transfer.npz")
    choices = np.load(BANK / "choices.npz")
    fixed = json.loads((D / "results.json").read_text())["fixed_source_command"]
    idx = [0, 2]
    rows = []
    for i in idx:
        p = e["props"][i]
        g = e["ids"][i] // 4
        clips = []
        for j, probe in enumerate(["sag", "flick"]):
            _, f = execute(
                p, [0, 0, 0.65], 45007 + g * 3 + j, probe=probe, capture=True
            )
            clips.append((f, None))
        for cmd in [fixed, e["actions"][choices["pooled-31"][i]]]:
            y, f = execute(p, cmd, 7801 + 3 * g, capture=True)
            clips.append((f, bool(y[0])))
        rows.append(clips)
    images = []
    dur = []
    for j, label in enumerate(
        [
            "Release the unsupported sheet",
            "Flick the clamp, then watch it settle",
            "Feed with the same fixed recipe",
            "Feed with the recipe selected from the probes",
        ]
    ):
        for k in range(len(rows[0][j][0])):
            im = Image.new("RGB", (982, 365), "#f2efe7")
            d = ImageDraw.Draw(im)
            d.text(
                (20, 12),
                "Feed flexible stock into a machine inlet",
                font=font(25, True),
                fill="#243d45",
            )
            d.text((22, 51), label, font=font(17), fill="#243d45")
            for col, panel in enumerate(rows):
                left = 17 + 482 * col
                d.rounded_rectangle(
                    (left, 85, left + 463, 298), radius=10, fill="white"
                )
                d.text(
                    (left + 12, 98),
                    ["More flexible stock", "Stiffer stock"][col],
                    font=font(16, True),
                    fill="#243d45",
                )
                f, passed = panel[j]

                def pt(x, y):
                    return left + 268 + 1530 * x, 194 - 1530 * y

                if j >= 2:
                    for side in (-1, 1):
                        pts = [
                            pt(x, side * y)
                            for x, y in [(0, GAP), (0.1, GAP), (0.1, JAW), (0, JAW)]
                        ]
                        d.polygon(pts, fill="#a1aaa6")
                    cx, cy = pt(0.018, 0)
                    d.line((cx, cy - 6, cx, cy + 6), fill="#a66046", width=2)
                pts = [pt(*xy) for xy in f[k]]
                d.line(pts, fill="#316d7b", width=4)
                x, y = pts[0]
                d.rectangle((x - 7, y - 5, x + 3, y + 5), fill="#b75a3f")
                x, y = pts[-1]
                d.ellipse((x - 4, y - 4, x + 4, y + 4), fill="#41956c")
                if j >= 2 and k >= len(f) - 2:
                    d.text(
                        (left + 12, 269),
                        "Entered guide" if passed else "Missed or stopped short",
                        font=font(15, True),
                        fill="#33775e" if passed else "#9b4b38",
                    )
            d.text(
                (21, 319),
                "Same length, mass and guide friction. Green dot = leading edge. Rust block = robot clamp.",
                font=font(15),
                fill="#334e53",
            )
            images.append(im)
            dur.append(850 if k == len(rows[0][j][0]) - 1 else (75 if j < 2 else 40))
            if j == 3 and k == len(rows[0][j][0]) - 1:
                im.save(D / "sheet-end.png")
    images[0].save(
        D / "sheet.gif",
        save_all=True,
        append_images=images[1:],
        duration=dur,
        loop=0,
        optimize=True,
    )


def audit():
    e = np.load(BANK / "transfer.npz")
    index = np.repeat(np.arange(0, len(e["ids"]), 3), 4)
    ai = np.tile([1, 8, 16, 25], len(index) // 4)
    vals = []
    for i, j in zip(index, ai):
        p = e["props"][i]
        cmd = e["actions"][j]
        seed = 7801 + 3 * (e["ids"][i] // 4)
        vals.append(
            [
                execute(p, cmd, seed, rate=rt, links=n)[0]
                for rt, n in [(900, 6), (1800, 6), (1800, 9)]
            ]
        )
    vals = np.array(vals)
    res = {
        "n": len(vals),
        "replay_max_abs_difference": float(
            np.max(abs(vals[:, 0] - e["poses"][index, 0, ai]))
        ),
    }
    for j, key in [(1, "double_timestep_resolution"), (2, "nine_links_and_1800_hz")]:
        diff = np.linalg.norm(vals[:, 0, 1:3] - vals[:, j, 1:3], axis=-1) * 1000
        res[key] = {
            "median_p90_max_tip_change_mm": np.percentile(diff, [50, 90, 100]).tolist(),
            "success_disagreement": float(np.mean(vals[:, 0, 0] != vals[:, j, 0])),
        }
    (D / "audit.json").write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    draw_replays()
    audit()
