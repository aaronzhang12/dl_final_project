from collect import p, np, run, OUT
import json

p.connect(p.DIRECT)
dev = np.load(OUT / "runs.npz")["objects"]
test = np.load(OUT / "confirmation.npz")["objects"]
actions = (-0.024, -0.016, -0.008, 0.0, 0.008, 0.016, 0.024)
fits = []
for k in range(3):
    # Select from every contact offset and four feedback horizons using source objects only.
    sub = dev[dev[:, 0] == k][::3]
    candidates = [
        (offset, lead) for offset in actions for lead in (0.0, 0.05, 0.15, 0.3)
    ]
    errors = [
        np.mean(
            [
                run(obj, 28000 + j, "brake", offset, lookahead=lead)[0]
                for j, obj in enumerate(sub)
            ]
        )
        for offset, lead in candidates
    ]
    fits.append(candidates[np.argmin(errors)])
scores = [
    run(
        obj,
        19000 + j,
        "brake",
        fits[int(obj[0])][0],
        rate=480,
        lookahead=fits[int(obj[0])][1],
    )[0]
    * 1000
    for j, obj in enumerate(test)
]
result = {
    "selected": fits,
    "cost": np.mean(scores),
    "shape_costs": [np.mean(np.array(scores)[test[:, 0] == k]) for k in range(3)],
}
(OUT / "feedback.json").write_text(json.dumps(result, indent=2) + "\n")
