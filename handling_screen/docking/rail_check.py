"""Compare contact flags to independent geometric intersections in recorded frames."""

import json
import numpy as np
from collect import BANK
from sim import D, GAP, LIP, RAIL, simulate


def intersects(frame, props):
    # Separating axis test against two rectangular rails; the rounded lip lies
    # just upstream of these rectangles. A positive overlap here is unambiguous.
    gx, gy, ang = frame[:3]
    a, b = props[:2]
    c, s = np.cos(ang), np.sin(ang)
    for sign in (-1, 1):
        d = np.array([(1.7 + LIP) / 2 - gx, sign * (GAP + RAIL) - gy])
        for nx, ny in [(1, 0), (0, 1), (c, s), (-s, c)]:
            hull = a * abs(c * nx + s * ny) + b * abs(-s * nx + c * ny)
            wall = (1.7 - LIP) * abs(nx) / 2 + RAIL * abs(ny)
            if abs(d @ [nx, ny]) >= hull + wall - 0.0002:
                break
        else:
            return True
    return False


def main():
    results = {}
    for kind in ("cart", "tote"):
        e = np.load(BANK / f"{kind}-transfer.npz")
        oi = np.repeat(np.arange(32), 6)
        ai = np.tile([1, 6, 12, 18, 24, 33], 32)
        p = e["props"][oi]
        end, frames = simulate(
            kind, p, e["actions"][ai], e["ids"][oi] // 4 * 13 + 49000, capture=True
        )
        overlaps = np.array(
            [
                any(intersects(f, prop) for f in clip)
                for clip, prop in zip(frames.swapaxes(0, 1), p)
            ]
        )
        results[kind] = {
            "sampled": len(oi),
            "geometric_overlap_at_a_sample": int(sum(overlaps)),
            "overlap_but_no_contact_flag": int(sum(overlaps & (end[:, 3] == 0))),
        }
    (D / "rail-check.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
