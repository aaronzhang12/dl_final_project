"""Fresh perturbations and half timestep, scoring choices fixed on development data."""

from collect import run, p, np, OUT
from evaluate import moments, predict
from conveyor import route, ACTIONS
from PIL import Image, ImageDraw
import json


def main():
    p.connect(p.DIRECT)
    dev = np.load(OUT / "runs.npz")
    fresh = np.load(OUT / "confirmation.npz")
    objects = np.concatenate([dev["objects"], fresh["objects"]])
    m = np.concatenate([moments(dev["clips"]), moments(fresh["clips"])])
    tr = np.arange(len(objects)) < len(dev["objects"])
    te = ~tr
    summary = {}
    for task in ("push", "tray", "guide40", "guide75"):
        if task == "push":
            actions = (-0.024, -0.016, -0.008, 0, 0.008, 0.016, 0.024)
            y = dev["pushes"][..., 0] * 1000
        elif task == "tray":
            actions = (0.30, 0.42, 0.55, 0.70, 0.90, 1.15)
            raw = dev["trays"]
            y = raw[..., 1] + 2 * (raw[..., 0] > 0.020)
        else:
            actions = ACTIONS
            raw = np.load(OUT / "runs-conveyor.npy")
            goal = 0.040 if task == "guide40" else 0.075
            y = np.where(raw[..., 0] > 0, 1000 * abs(raw[..., 1] - goal), 200.0)
        labels = np.zeros((len(objects), len(actions)))
        labels[tr] = y.mean(1)
        choices = {
            k: predict(f, labels, tr, te, "mlp")[:, 0]
            for k, f in [
                ("static", m[:, :, 0, 0]),
                ("ordered", m),
                ("extrema", np.concatenate([m.max(-2), m.min(-2)], -1)),
            ]
        }
        choices["shape"] = np.array(
            [labels[tr & (objects[:, 0] == k)].mean(0).argmin() for k in objects[te, 0]]
        )
        vals = {k: [] for k in choices}
        if task == "push":
            vals["feedback"] = []
        gallery = Image.new("RGB", (6 * 128, 3 * 150), "white")
        draw = ImageDraw.Draw(gallery)
        for j, obj in enumerate(fresh["objects"]):
            seed = 19000 + j
            cache = {}
            for k, ids in choices.items():
                a = actions[ids[j]]
                if a not in cache:
                    if task.startswith("guide"):
                        v, _ = route(obj, seed, a, rate=480)
                        cost = abs(v[1] - goal) * 1000 if v[0] else 200.0
                    else:
                        v = run(obj, seed, task, a, rate=480)
                        cost = (
                            v[0] * 1000 if task == "push" else v[1] + 2 * (v[0] > 0.020)
                        )
                    cache[a] = cost
                vals[k].append(cache[a])
            if task == "push":
                vals["feedback"].append(
                    run(obj, seed, "feedback", 0, rate=480)[0] * 1000
                )
            if task == "push" and j in (0, 4, 8):
                row = j // 4
                frames = run(
                    obj,
                    seed,
                    task,
                    actions[choices["ordered"][j]],
                    rate=480,
                    capture=True,
                )
                draw.text(
                    (4, row * 150 + 2),
                    ["Box", "Cylinder", "Weighted ball"][row]
                    + "    applied push, successive camera frames",
                    fill="black",
                )
                for t, frame in enumerate(frames[::2]):
                    gallery.paste(
                        Image.fromarray(frame).resize((128, 128)),
                        (128 * t, row * 150 + 20),
                    )
        if task == "push":
            gallery.save(OUT / "fresh-push.png")
        summary[task] = {}
        for k, v in vals.items():
            g = (np.array(vals["static"]) - v).reshape(-1, 4).mean(1)
            ci = np.percentile(
                np.random.default_rng(11).choice(g, (5000, len(g))).mean(1), [2.5, 97.5]
            )
            summary[task][k] = {"cost": np.mean(v), "gain_ci": ci.tolist()}
        (OUT / "stress.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(task, flush=True)


if __name__ == "__main__":
    main()
