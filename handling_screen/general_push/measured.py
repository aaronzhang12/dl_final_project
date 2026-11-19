"""Action decomposition from repeated physical experiments, without synthetic contact maps."""

import json
import re
import zipfile
from pathlib import Path
import numpy as np

D = Path(__file__).resolve().parent
BANK = D.parent / "data" / "general-push"
PAT = re.compile(r"_i=0\.000_s=([-\d.]+)_t=([-\d.]+)_rep=(\d+).json$")
LEVEL = np.linspace(-1.5, 1.5, 31)
FRACTION = np.linspace(0, 1, 11)


def collect():
    skip = set((BANK / "unreliable.txt").read_text().splitlines())
    out = np.full((11, 31, 100, 3), np.nan)
    removed = 0
    with zipfile.ZipFile(BANK / "rect1_json.zip") as z:
        for n in z.namelist():
            hit = PAT.search(n)
            if not hit:
                continue
            if Path(n).name in skip:
                removed += 1
                continue
            f, a, r = hit.groups()
            record = json.loads(z.read(n))
            obj = np.asarray(record["object_pose"])
            obj = obj[np.argsort(obj[:, 0], kind="stable"), 1:]
            d = obj[-1, :2] - obj[0, :2]
            start = obj[0, 2]
            c, s = np.cos(start), np.sin(start)
            yaw = np.angle(np.exp(1j * (obj[-1, 2] - start)))
            out[round(float(f) * 10), round(float(a) * 10) + 15, int(r)] = [
                1000 * (c * d[0] + s * d[1]),
                1000 * (-s * d[0] + c * d[1]),
                yaw,
            ]
    np.savez_compressed(BANK / "square.npz", poses=out, removed=removed)


def run():
    file = BANK / "square.npz"
    if not file.exists():
        collect()
    data = np.load(file)
    y = data["poses"]
    mu = np.nanmean(y, 2)
    # Balanced variance across grid cells; each command has equal weight.
    allmean = mu.mean((0, 1))
    loc = mu.mean(1) - allmean
    ang = mu.mean(0) - allmean
    both = mu - allmean - loc[:, None] - ang[None]
    noise = np.nanmean((y - mu[:, :, None]) ** 2, 2).mean((0, 1))
    components = np.stack(
        [np.mean(loc**2, 0), np.mean(ang**2, 0), np.mean(both**2, (0, 1)), noise]
    )
    report = {
        "archive_side0_rows": int(np.isfinite(y[..., 0]).sum() + data["removed"]),
        "removed_listed": int(data["removed"]),
        "valid": int(np.isfinite(y[..., 0]).sum()),
        "per_cell_min_max": [
            int(a(np.isfinite(y[..., 0]).sum(2))) for a in (np.min, np.max)
        ],
        "variance_fraction_by_xy_yaw": (components / components.sum(0)).tolist(),
        "repeat_sd_mm_mm_deg": (np.sqrt(noise) * [1, 1, 180 / np.pi]).tolist(),
        "mean_endpoints_at_zero_angle": mu[:, 15].tolist(),
        "selection": {},
    }
    # Face direction measured from the centered normal command on development repeats.
    baseline = np.nanmean(y[5, 15, :50, :2], 0)
    axis = baseline / np.linalg.norm(baseline)
    lateral = np.array([-axis[1], axis[0]])
    goals = np.array(
        [
            [*(dist * axis + offset * lateral), np.deg2rad(angle)]
            for dist in (4, 8)
            for offset in (-2, 0, 2)
            for angle in (-5, 0, 5)
        ]
    )
    delta = y[:, :, :, None] - goals
    e = np.hypot(
        np.linalg.norm(delta[..., :2], axis=-1), 90 * np.sin(delta[..., 2] / 2)
    )
    ri, ci = np.indices((11, 31))
    dev = np.nanmean(e[:, :, :50], 2)
    for name, mask in [
        ("center_normal", (ri == 5) & (ci == 15)),
        ("location_only", ci == 15),
        ("angle_only", ri == 5),
        ("both", ri >= 0),
    ]:
        pick = np.where(mask[:, :, None], dev, np.inf).reshape(-1, len(goals)).argmin(0)
        a, b = np.unravel_index(pick, (11, 31))
        val = e[a, b, 50:, np.arange(len(goals))]
        report["selection"][name] = float(np.nanmean(np.nanmean(val, 1)))
    (D / "physical.json").write_text(json.dumps(report, indent=2) + "\n")
    return mu


if __name__ == "__main__":
    run()
