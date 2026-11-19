"""Show the insert and its carrier in an explicitly diagnostic overlay."""

import math
from PIL import Image, ImageDraw

from review import font
from simulator import D, build, NUDGE, execute, render


def rotate(points, x, y, theta):
    c, s = math.cos(theta), math.sin(theta)
    return [(x + c * u - s * v, y + s * u + c * v) for u, v in points]


def rectangle(hx, hy):
    return [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]


def main():
    # Use the same pitcher build, table, support layout, probe and reset in all panels.
    scan, v = 7, 8
    spec = build(scan, v)
    radius = spec[3]
    clips = [
        execute(spec, 0, 1, k, NUDGE, 51000 + scan * 1000 + 10 * v, capture=True)[1]
        for k in (2, 3, 4, 5)
    ]
    out = []
    for t in range(len(clips[0])):
        im = Image.new("RGB", (892, 408), "#f3f0e9")
        d = ImageDraw.Draw(im)
        d.text(
            (14, 9),
            "What stays the same when the weight moves?",
            font=font(23, True),
            fill="#223e46",
        )
        d.text(
            (15, 44),
            "Equal-mass inserts receive the same nudge inside the same pitcher. The lining and insert shape persist.",
            font=font(16),
            fill="#334d54",
        )
        for j, frames in enumerate(clips):
            state = frames[t]
            left = 12 + 219 * j
            span = 0.285
            size = 213
            cx, cy = 0.027, 0
            cam = render(spec, state, size=size, span=span, center=(cx, cy))
            draw = ImageDraw.Draw(cam)

            def pt(p):
                return (
                    size / 2 + (p[0] - cx) * size / span,
                    size / 2 - (p[1] - cy) * size / span,
                )

            x, y, theta = state[:3]
            px, py, ang = state[5:8]
            walls = [
                pt(p)
                for p in rotate(rectangle(0.71 * radius, 0.59 * radius), x, y, theta)
            ]
            draw.polygon(walls, fill="#e3dfd5", outline="#725d5e", width=2)
            if j < 2:
                xx, yy = pt((px, py))
                r = 0.22 * radius * size / span
                draw.ellipse((xx - r, yy - r, xx + r, yy + r), fill="#ae4d80")
            else:
                points = rotate(rectangle(0.27 * radius, 0.115 * radius), px, py, ang)
                draw.polygon([pt(p) for p in points], fill="#ae4d80")
            name = "Round slider" if j < 2 else "Oblong slider"
            lining = "Low lining friction" if j % 2 == 0 else "High lining friction"
            d.text((left, 86), name, font=font(17, True), fill="#213b44")
            d.text((left, 110), lining, font=font(15), fill="#41565b")
            im.paste(cam, (left, 141))
        d.text(
            (14, 370),
            "Cutaway for inspection. The robot sees only the exterior. Each scored push starts from an independent reset.",
            font=font(15),
            fill="#334d54",
        )
        out.append(im)
    out[0].save(
        D / "contents.gif",
        save_all=True,
        append_images=out[1:],
        duration=[110] * (len(out) - 1) + [1300],
        loop=0,
    )


if __name__ == "__main__":
    main()
