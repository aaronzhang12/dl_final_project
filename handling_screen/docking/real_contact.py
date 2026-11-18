"""Render a matched pair from the original MIT measured pushes in a public subset."""

import hashlib
import json
import re
import zipfile
import numpy as np
from PIL import Image, ImageDraw
from collect import BANK, corners
from visuals import font, INK, BG
from sim import D, wrap


def main():
    archive = BANK / "mit-subset.zip"
    z = zipfile.ZipFile(archive)
    names = sorted(n for n in z.namelist() if "/data/" in n and n.endswith(".json"))
    cond = {}
    for n in names:
        key = re.search(r"_i=(.*?)_s=(.*?)_t=(.*?)\.json", n)
        side, at, angle = map(float, key.groups())
        cond.setdefault((side, at), []).append((angle, n))
    pairs = [k for k, v in cond.items() if len(v) > 1]
    assert len(pairs) == 1
    im = Image.new("RGB", (940, 420), BG)
    draw = ImageDraw.Draw(im)
    draw.text(
        (23, 16),
        "Same contact point, different approach angle",
        font=font(25, True),
        fill=INK,
    )
    draw.text(
        (24, 54),
        "MIT robot measurements   ·   square on plywood   ·   100 mm/s",
        font=font(16),
        fill=INK,
    )
    out = []
    for ix, (angle, name) in enumerate(sorted(cond[pairs[0]], reverse=True)):
        record = json.loads(z.read(name))
        obj, tip = (np.array(record[k]) for k in ("object_pose", "tip_pose"))
        obj = obj[np.argsort(obj[:, 0])]
        tip = tip[np.argsort(tip[:, 0])]
        x, y, initial = obj[0, 1:4]

        def align(p):
            c, s = np.cos(initial), np.sin(initial)
            dx, dy = p[:, 1] - x, p[:, 2] - y
            return np.column_stack([c * dx + s * dy, -s * dx + c * dy])

        v, tool = align(obj), align(tip)
        theta = wrap(obj[-1, 3] - initial)
        disp = np.linalg.norm(v[-1]) * 1000
        left = 21 + 455 * ix
        draw.rounded_rectangle([left, 97, left + 440, 365], radius=9, fill="white")
        draw.text(
            (left + 14, 109),
            f"{np.degrees(angle):.0f}° approach",
            font=font(18, True),
            fill=INK,
        )

        def pt(x, y):
            return (left + 205 + 1300 * x, 236 - 1300 * y)

        for q, col in [
            (corners(0, 0, 0, 0.045, 0.045), "#a6aba7"),
            (corners(*v[-1], theta, 0.045, 0.045), "#488e8b"),
        ]:
            poly = [pt(*p) for p in q]
            draw.line(poly + poly[:1], fill=col, width=3)
        draw.line([pt(*p) for p in tool], fill="#b3543b", width=3)
        draw.line([pt(*p) for p in v], fill="#316965", width=3)
        draw.text(
            (left + 14, 333),
            f"Center moved {disp:.1f} mm   ·   yaw changed {np.degrees(theta):+.1f}°",
            font=font(15),
            fill=INK,
        )
        out.append(
            {
                "trial": name.split("/")[-1],
                "displacement_mm": disp,
                "yaw_deg": float(np.degrees(theta)),
                "body_frame_xy_mm": (v[-1] * 1000).tolist(),
            }
        )
    draw.text(
        (24, 385),
        "Gray = start    ·    Teal = final object and center track    ·    Rust = measured fingertip track",
        font=font(15),
        fill=INK,
    )
    im.save(D / "real-contact.png")
    (D / "real-contact.json").write_text(
        json.dumps(
            {
                "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                "trials_in_archive": len(names),
                "matched_pairs": len(pairs),
                "results": out,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
