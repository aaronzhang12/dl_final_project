"""Hold perturbations and exterior geometry identical within each physical quartet."""

from upright import D, np, object_at, sim, A
from parking import run, p, A as PUSH
from score import losses
import json


def analyze(raw, objects, task):
    data = {"objects": np.array(objects), "out": raw, "poses": raw}
    cost = losses(task, data)[0]
    n, r, g, a = cost.shape
    grouped = cost.reshape(-1, 4, r, g, a)
    report = {}
    for name, bits in [
        ("geometry", 0),
        ("friction", 2),
        ("load_or_mount", 1),
        ("both", 3),
    ]:
        results = []
        for v in range(4):
            mix = np.where((np.arange(4) & bits) == (v & bits))[0]
            selected = grouped[:, mix].mean(1)[:, ::-1].argmin(-1)
            results.append(
                np.take_along_axis(grouped[:, v], selected[..., None], -1)[..., 0]
            )
        report[name] = float(np.mean(results))
    if task == "laydown":
        pair = raw.reshape(-1, 4, *raw.shape[1:])
        shifts = abs(pair[:, ::2, ..., 0] - pair[:, 1::2, ..., 0])
        flips = (pair[:, ::2, ..., 1] > np.pi / 4) != (
            pair[:, 1::2, ..., 1] > np.pi / 4
        )
        report.update(
            displacement_delta_median_mm=float(np.median(shifts)),
            displacement_delta_p90_mm=float(np.percentile(shifts, 90)),
            tip_class_changed=float(flips.mean()),
        )
    return report


def main():
    p.connect(p.DIRECT)
    out = {}
    for task in ("laydown", "parking"):
        raw = []
        objects = []
        bank = np.load(D / "parking-transfer.npz")["objects"]
        for j in range(80):
            obj = object_at(400 + j) if task == "laydown" else bank[j]
            objects.append(obj)
            row = []
            for r in (0, 1):
                seed = 80800 + 10 * (j // 4) + r
                if task == "laydown":
                    row.append(
                        [sim(obj, seed, "move", a, 360, compliant=True)[1] for a in A]
                    )
                else:
                    row.append([run(obj, seed, "parking", a, rate=360) for a in PUSH])
            raw.append(row)
        out[task] = analyze(np.array(raw), objects, task)
        (D / "twins.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
