"""Generate independent probe clips and two matched menu executions per object."""

import argparse
import numpy as np
from PIL import Image, ImageDraw
from sim import objects, actions, simulate, PROBES, D, TIP

BANK = D.parent / "data" / "docking"
OUTLINE = (53, 137, 139)


def corners(x, y, theta, a, b):
    pts = np.array([[-a, -b], [a, -b], [a, b], [-a, b]])
    c, s = np.cos(theta), np.sin(theta)
    return np.column_stack(
        [c * pts[:, 0] - s * pts[:, 1] + x, s * pts[:, 0] + c * pts[:, 1] + y]
    )


def camera(row, prop):
    x, y, theta, tx, ty = row[:5]
    a, b = prop[:2]
    im = Image.new("RGB", (202, 140), (232, 228, 217))
    draw = ImageDraw.Draw(im)

    def pt(x, y):
        return (32 + 350 * x, 70 - 350 * y)

    draw.polygon([pt(i, j) for i, j in corners(x, y, theta, a, b)], fill=OUTLINE)
    c, s = np.cos(theta), np.sin(theta)
    draw.line(
        [pt(x, y), pt(x + 0.66 * a * c, y + 0.66 * a * s)],
        fill=(242, 208, 125),
        width=2,
    )
    cx, cy = pt(tx, ty)
    draw.ellipse(
        [cx - TIP * 350, cy - TIP * 350, cx + TIP * 350, cy + TIP * 350],
        fill=(193, 82, 47),
    )
    return np.asarray(im.resize((101, 70), Image.Resampling.BOX))


def build(kind, split):
    curved = split.startswith("curve")
    groups = {
        "source": range(72),
        "transfer": range(501, 537),
        "curve-source": range(24),
        "curve-transfer": range(851, 875),
    }[split]
    groups = np.array(groups)
    ids = np.repeat(groups, 4) * 4 + np.tile(np.arange(4), len(groups))
    props = objects(groups)
    if split.endswith("source"):
        props, ids = props[ids % 4 != 3], ids[ids % 4 != 3]
    menu = actions(
        {"source": 431, "transfer": 986, "curve-source": 828, "curve-transfer": 719}[
            split
        ],
        36,
    )
    turns = np.random.default_rng(83 if split.endswith("source") else 601).permutation(
        np.radians(np.r_[np.linspace(-55, -30, 18), np.linspace(30, 55, 18)])
    )
    # Both test repeats experience unseen caster directions / puck positions.
    probes = []
    for j, probe in enumerate(PROBES):
        _, frames = simulate(
            kind,
            props,
            np.tile(probe, (len(ids), 1)),
            (ids // 4) * 13 + 71000 + j,
            probe=True,
            capture=True,
        )
        probes.append(
            np.array(
                [
                    [camera(f, p) for f in clip]
                    for clip, p in zip(frames.swapaxes(0, 1), props)
                ]
            )
        )
    all_poses = []
    for r in range(2):
        poses = []
        for start in range(0, len(ids), 48):
            pr = props[start : start + 48]
            params = np.repeat(pr, len(menu), axis=0)
            cmd = np.tile(menu, (len(pr), 1))
            seeds = np.repeat(ids[start : start + 48] // 4 * 13 + 49000 + r, len(menu))
            result, _ = simulate(
                kind,
                params,
                cmd,
                seeds,
                turn=np.tile(turns, len(pr)) if curved else None,
            )
            poses.append(result.reshape(len(pr), len(menu), -1))
        all_poses.append(np.concatenate(poses))
    BANK.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        BANK / f"{kind}-{split}.npz",
        ids=ids,
        props=props,
        clips=np.stack(probes, axis=1),
        poses=np.stack(all_poses, axis=1),
        actions=menu,
        turns=turns if curved else [],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["cart", "tote"])
    parser.add_argument(
        "split", choices=["source", "transfer", "curve-source", "curve-transfer"]
    )
    a = parser.parse_args()
    build(a.kind, a.split)
