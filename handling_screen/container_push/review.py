"""Review the prespecified mug episode and the physics of both screens."""

import json
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fixed_bank import fixed_spec
from simulator import (
    ACTIONS,
    D,
    BANK,
    SHAPES,
    GOALS,
    build,
    execute,
    NUDGE,
    JOG,
    render,
)
from assets import HOLDOUT, NAMES


def font(size, bold=False):
    paths = [
        Path(
            "/System/Library/Fonts/Supplemental/Arial"
            + (" Bold" if bold else "")
            + ".ttf"
        ),
        Path(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans"
            + ("-Bold" if bold else "")
            + ".ttf"
        ),
    ]
    return next(
        (ImageFont.truetype(str(p), size) for p in paths if p.exists()),
        ImageFont.load_default(size=size),
    )


def roster():
    im = Image.new("RGB", (980, 793), "#f3f0e9")
    d = ImageDraw.Draw(im)
    d.text(
        (14, 9),
        "Household containers used in the pushing pilots",
        font=font(24, True),
        fill="#203e46",
    )
    d.text(
        (15, 43),
        "Overhead views from YCB scans. The white bar in each panel spans 40 mm.",
        font=font(17),
        fill="#284750",
    )
    for i, s in enumerate(SHAPES):
        x, y = 12 + (i % 6) * 160, 77 + (i // 6) * 178
        spec = list(build(i, 0))
        spec[1] = 1.0
        span = max(0.155, s["sprite_span_m"] * 1.06)
        scene = render(
            spec,
            [0, 0, 0, np.nan, np.nan, np.nan, np.nan, np.nan, 0, 0],
            size=131,
            span=span,
            center=(0, 0),
        )
        draw = ImageDraw.Draw(scene)
        draw.line([(7, 122), (7 + 131 * 0.04 / span, 122)], fill="#596769", width=5)
        draw.line([(7, 122), (7 + 131 * 0.04 / span, 122)], fill="white", width=2)
        im.paste(scene, (x, y))
        name = (
            s["name"]
            .split("_", 1)[1]
            .replace("_", " ")
            .replace("master chef can", "coffee can")
            .replace("pitcher base", "pitcher")
            .replace("cups", "stacking cup")
        )
        d.text((x, y + 134), name, font=font(15, True), fill="#203e46")
        split = (
            "first holdout"
            if i in HOLDOUT
            else (
                "closing holdout"
                if i >= 17
                else (
                    "empty-pad holdout"
                    if i >= 14
                    else "second holdout" if i >= len(NAMES) else ""
                )
            )
        )
        if split:
            d.text((x, y + 153), split, font=font(13), fill="#935138")
    im.save(D / "scanned-containers.png")


def mug():
    scan, v, table, support, content = 10, 8, 0, 1, 4
    spec = build(scan, v)
    cfg = np.load(BANK / "choices.npz")
    row = np.flatnonzero(
        (cfg["ids"] == [scan, v, table, support, content]).all(1)
    ).item()
    goal = np.flatnonzero(np.isclose(GOALS, [0.125, 0, 0]).all(1)).item()
    seed = 93000 + scan * 1000 + v * 10
    initial = execute(spec, table, support, content, NUDGE, seed, capture=True)[1][
        0, :3
    ]
    target = initial + GOALS[goal]
    frames = []
    stats = {}
    for stage in range(2):
        clips = []
        for col in range(2):
            if stage == 0:
                cmd = (NUDGE, JOG)[col]
                use_seed = 51000 + scan * 1000 + v * 10 + col
            else:
                key = ["shared", "ordered-31"][col]
                cmd = ACTIONS[cfg[key][row, goal]]
                use_seed = seed
            out, seq = execute(
                spec,
                table,
                support,
                content,
                cmd,
                use_seed,
                jog=(stage == 0 and col == 1),
                capture=True,
            )
            if stage == 1:
                stats[key] = dict(
                    action=int(cfg[key][row, goal]),
                    delta_xy_mm=(np.array(out[:2]) * 1000).tolist(),
                    yaw_degrees=float(np.rad2deg(out[2])),
                )
            clips.append(seq)
        for t in range(21):
            im = Image.new("RGB", (810, 393), "#f3f0e9")
            d = ImageDraw.Draw(im)
            d.text(
                (14, 8),
                "Parking an unfamiliar mug",
                font=font(25, True),
                fill="#213c43",
            )
            d.text(
                (16, 44),
                [
                    "Before the push, film two separately reset interactions.",
                    "Goal: move 125 mm forward and restore the starting heading.",
                ][stage],
                font=font(17),
                fill="#314d51",
            )
            for col, seq in enumerate(clips):
                left = 17 + col * 398
                label = (
                    ["Off-center nudge", "Out-and-back tray jog"]
                    if stage == 0
                    else ["Common push for this goal", "Push selected from both clips"]
                )[col]
                d.text((left, 76), label, font=font(17, True), fill="#23404b")
                img = render(
                    spec,
                    seq[t],
                    size=330,
                    span=0.38,
                    center=(0.068, 0),
                    goal=target if stage else None,
                )
                im.paste(img.crop((0, 42, 330, 280)), (left, 104))
                if stage and t == 20:
                    pose = stats[["shared", "ordered-31"][col]]
                    x, y = pose["delta_xy_mm"]
                    d.text(
                        (left, 349),
                        f"Actual  {x:.0f} mm forward, {y:+.0f} mm lateral, {pose['yaw_degrees']:+.0f}°",
                        font=font(15),
                        fill="#223c42",
                    )
            if not stage or t < 20:
                d.text(
                    (16, 354),
                    "Orange = fingertip    Gold = heading mark    Purple = target center and heading",
                    font=font(16),
                    fill="#314d51",
                )
            frames.append(im)
    frames[0].save(
        D / "mug.gif",
        save_all=True,
        append_images=frames[1:],
        duration=[95] * 20 + [750] + [95] * 20 + [1300],
        loop=0,
    )
    frames[-1].save(D / "mug-end.png")
    return stats


def audit():
    report = {}
    for fixed, scans in [(False, range(11)), (True, range(11, 14))]:
        values = []
        for scan in scans:
            v = 31 if fixed else 8
            if fixed:
                spec, stiff = fixed_spec(scan, v)
            else:
                spec = build(scan, v)
            rows = np.load(BANK / f"{'fixed' if fixed else 'build'}-{scan}-{v}.npz")[
                "poses"
            ]
            for first, kind, act in product(
                range(2), range(8 if fixed else 6), [0, 8, 16]
            ):
                support = 1
                idx = first * 8 + kind if fixed else first * 12 + support * 6 + kind
                kw = {"contact": stiff[first]} if fixed else {}
                d = {}
                seed = (115201 if fixed else 93000) + scan * 1000 + v * 10
                args = (spec, 0 if fixed else first, support, kind, ACTIONS[act], seed)
                rate = 480 if fixed else 240
                a, _ = execute(*args, rate=rate, diagnostic=d, **kw)
                b, _ = execute(*args, rate=2 * rate, **kw)
                original = rows[idx, 0, act]
                values.append(
                    [
                        max(abs(original - a)),
                        np.linalg.norm(np.array(b[:2]) - a[:2]) * 1000,
                        abs(np.rad2deg(np.angle(np.exp(1j * (b[2] - a[2]))))),
                        d["max_center_escape_mm"],
                        d["max_indentation_mm"],
                        d["terminal_speed_mm_s"],
                    ]
                )
        report["fixed" if fixed else "mixed"] = {
            "n": len(values),
            "columns": [
                "replay_max_abs",
                "xy_double_rate_mm",
                "yaw_double_rate_degrees",
                "insert_center_escape_mm",
                "max_normal_indentation_mm",
                "terminal_speed_mm_s",
            ],
            "median_p90_max": np.percentile(values, [50, 90, 100], axis=0).tolist(),
        }
    report["mug"] = mug()
    (D / "audit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    roster()
    audit()
