"""Side-by-side external and diagnostic replays rendered from the same physical states."""

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from collect import BANK, corners
from sim import D, PROBES, GOALS, simulate, LIP, GAP, RAIL, TIP

BG = "#f4f1e9"
INK = "#203b40"
BODY = "#4b9995"


def font(n, bold=False):
    for p in [
        "/System/Library/Fonts/Supplemental/Arial" + (" Bold" if bold else "") + ".ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans"
        + ("-Bold" if bold else "")
        + ".ttf",
    ]:
        if Path(p).exists():
            return ImageFont.truetype(p, n)
    return ImageFont.load_default(size=n)


def render(kind):
    bank = np.load(BANK / f"{kind}-transfer.npz")
    obj = 1
    g = 7
    goal = GOALS[g]
    props = bank["props"][[obj]]
    index = np.load(BANK / f"{kind}-choices.npz")["pooled-31"][obj, g]
    menu = bank["actions"][[index]]
    group = bank["ids"][obj] // 4
    phases = []
    for j, cmd in enumerate(PROBES):
        _, f = simulate(
            kind, props, cmd[None], [group * 13 + 71000 + j], probe=True, capture=True
        )
        phases.append(f[:, 0])
    _, f = simulate(kind, props, menu, [group * 13 + 49000], capture=True)
    phases.append(f[:, 0])
    a, b, _, com = props[0, :4]
    up = max(0.29, max(float(np.max(f[:, 0])) for f in phases) + a + 0.02)
    scale = min(
        435 / (up + 0.095),
        245 / (max(0.16, max(abs(f[:, 1]).max() for f in phases) + b + 0.015) * 2),
    )
    frames = []
    key = []
    for j, states in enumerate(phases):
        for it, state in enumerate(states):
            x, y, theta, tx, ty, px, py = state[:7]
            im = Image.new("RGB", (980, 455), BG)
            draw = ImageDraw.Draw(im)
            draw.text(
                (23, 15),
                "Dock a swivel cart"
                if kind == "cart"
                else "Dock a tote carrying a loose puck",
                font=font(26, True),
                fill=INK,
            )
            draw.text(
                (24, 53),
                [
                    "Probe 1   ·   short angled nudge",
                    "Probe 2   ·   opposite nudge from a fresh start",
                    "Dock   ·   fresh start, trajectory selected from the two clips",
                ][j],
                font=font(17),
                fill=INK,
            )
            for q, title in enumerate(
                ["Exterior available to the learner", "Diagnostic cutaway"]
            ):
                left = 21 + 483 * q
                draw.rounded_rectangle(
                    [left, 90, left + 454, 371], radius=10, fill="#ffffff"
                )
                draw.text((left + 13, 101), title, font=font(15, True), fill=INK)

                def pt(x, y):
                    return (left + 15 + 0.088 * scale + x * scale, 247 - y * scale)

                def poly(points, **kw):
                    draw.polygon([pt(*p) for p in points], **kw)

                def dot(x, y, r, color):
                    cx, cy = pt(x, y)
                    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color)

                if j == 2:
                    for sign in (-1, 1):
                        poly(
                            [
                                (LIP, sign * GAP),
                                (up, sign * GAP),
                                (up, sign * (GAP + 2 * RAIL)),
                                (LIP, sign * (GAP + 2 * RAIL)),
                            ],
                            fill="#959a99",
                        )
                    target = [pt(*p) for p in corners(*goal, a, b)]
                    draw.line(target + target[:1], fill="#9f7151", width=3)
                    cx, cy = pt(*goal[:2])
                    draw.line((cx - 6, cy, cx + 6, cy), fill="#9f7151", width=2)
                    draw.line((cx, cy - 6, cx, cy + 6), fill="#9f7151", width=2)
                if it > 0:
                    trail = [pt(*v[:2]) for v in states[: it + 1]]
                    draw.line(trail, fill="#abc5c3", width=3)
                outline = [pt(*p) for p in corners(x, y, theta, a, b)]
                draw.polygon(outline, fill=BODY if q == 0 else "#daede7")
                draw.line(outline + outline[:1], fill=INK, width=2)
                c, s = np.cos(theta), np.sin(theta)
                if q == 0:
                    draw.line(
                        [pt(x, y), pt(x + 0.66 * a * c, y + 0.66 * a * s)],
                        width=3,
                        fill="#ffe393",
                    )
                else:
                    dot(x - s * com, y + c * com, 3, "#b44b81")
                    if kind == "tote":
                        dot(px, py, 0.014 * scale, "#4265a0")
                    else:
                        for u, v, angle in zip(
                            [-0.71 * a, -0.71 * a, 0.71 * a, 0.71 * a],
                            [-0.68 * b, 0.68 * b, -0.68 * b, 0.68 * b],
                            state[7:11],
                        ):
                            wx, wy = x + c * u - s * v, y + s * u + c * v
                            nx, ny = np.cos(angle), np.sin(angle)
                            cx, cy = wx - props[0, 8] * nx, wy - props[0, 8] * ny
                            draw.line([pt(wx, wy), pt(cx, cy)], width=2, fill="#65776f")
                            draw.line(
                                [
                                    pt(cx - 0.007 * nx, cy - 0.007 * ny),
                                    pt(cx + 0.007 * nx, cy + 0.007 * ny),
                                ],
                                width=5,
                                fill="#4265a0",
                            )
                            dot(wx, wy, 2, "#344d54")
                dot(tx, ty, TIP * scale, "#ba593f")
                if j == 2 and state[-1]:
                    draw.text(
                        (left + 13, 342),
                        "Rail touched",
                        font=font(13, True),
                        fill="#ad423b",
                    )
            draw.text(
                (24, 386),
                "Rust dot = robot fingertip     ·     Brown outline = requested pose",
                font=font(15),
                fill=INK,
            )
            desc = (
                "Blue wheels swivel beneath the deck"
                if kind == "cart"
                else "Blue puck can slide and strike the inside walls"
            )
            draw.text(
                (24, 413),
                desc + "     ·     Pink dot = fixed shell center of mass",
                font=font(15),
                fill=INK,
            )
            frames.append(im)
            if it == len(states) - 1:
                key.append(im.copy())
    frames[0].save(
        D / f"{kind}.gif",
        save_all=True,
        append_images=frames[1:],
        duration=[95] * 15 + [750] + [95] * 15 + [750] + [55] * 48 + [1400],
        loop=0,
        optimize=True,
    )
    key[2].save(D / f"{kind}-end.png")
    return key


if __name__ == "__main__":
    for system in ("cart", "tote"):
        render(system)
