"""Replay the same probe on the corrected low-profile collision boundaries."""

import numpy as np
from PIL import Image, ImageDraw
from outlines import boundary, register
from bench import D, PROBES, run, setup, render, SHAPES
from figures import font


def movie():
    register()
    panels = []
    for i in (20, 25):
        j = 43
        case = setup(i, j)
        spec = case[0]
        bd = boundary(i, j)
        span = max(0.30, SHAPES[i]["sprite_span_m"] * spec[1] + 0.12)
        cols = []
        for h, cmd in enumerate(PROBES):
            _, states = run(
                case, cmd, 131402 + 100 * i + 3 * j + h, capture=True, boundary=bd
            )
            frame = []
            for state in states:
                im = render(spec, state, size=310, span=span, center=(0.025, 0))
                draw = ImageDraw.Draw(im)
                yaw = state[2]
                rot = np.array(
                    [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
                )
                for ring in bd.rings:
                    xy = (ring @ rot.T + state[:2] - [0.025, 0]) * [
                        310 / span,
                        -310 / span,
                    ] + 155
                    draw.line(
                        [tuple(pt) for pt in np.vstack([xy, xy[0]])],
                        fill="#244763",
                        width=2,
                    )
                frame.append(im)
            cols.append(frame)
        panels.append(cols)
    imgs = []
    for h in (0, 1):
        for t in range(18):
            im = Image.new("RGB", (660, 440), "#f8f8f5")
            d = ImageDraw.Draw(im)
            d.text(
                (16, 9),
                "An ordinary nudge on two unfamiliar tools",
                font=font(23, True),
                fill="#202b35",
            )
            d.text(
                (16, 46),
                f"Nudge {h+1}    ·    stroke {PROBES[h][2]*1000:.0f} mm    ·    mean speed {PROBES[h][3]:.2f} m/s",
                font=font(15),
                fill="#202b35",
            )
            for k, title in enumerate(("Power drill", "Large clamp")):
                x = 15 + k * 323
                d.text((x, 76), title, font=font(16, True), fill="#202b35")
                im.paste(panels[k][h][t], (x, 103))
            d.text(
                (15, 418),
                "Rust = fingertip    ·    dark outline = material within reach of the low fingertip",
                font=font(13),
                fill="#202b35",
            )
            imgs.append(im)
    imgs[0].save(
        D / "tool-nudges.gif",
        save_all=True,
        append_images=imgs[1:],
        duration=[125] * 17 + [700] + [125] * 17 + [900],
        loop=0,
    )


if __name__ == "__main__":
    movie()
