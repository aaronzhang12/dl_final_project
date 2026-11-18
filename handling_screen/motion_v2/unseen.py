"""Forward model: reusable eight-dimensional RGB code plus continuous push parameters."""

from score import D, np, torch, nn, pixels, json
from itertools import product

SOURCE = list(product((-0.021, -0.010, 0, 0.010, 0.021), (0.095, 0.145), (0.25, 0.65)))
NEW = list(product((-0.017, -0.006, 0.006, 0.017), (0.108, 0.132), (0.34, 0.54)))
GOALS = [(x, side * 20, side * np.deg2rad(30)) for x in (90, 125) for side in (-1, 1)]


def actions(a):
    return torch.FloatTensor((np.array(a) - [0, 0.120, 0.45]) / [0.021, 0.025, 0.20])


class Forward(nn.Module):
    def __init__(self, mode, action_features=3):
        super().__init__()
        self.mode = mode
        self.frame = nn.Sequential(nn.Linear(768, 48), nn.LayerNorm(48), nn.GELU())
        self.gru = nn.GRU(48, 48, batch_first=True)
        self.code = nn.Sequential(nn.Linear(96, 24), nn.GELU(), nn.Linear(24, 8))
        if mode == "tracked":
            self.code = nn.Sequential(nn.Linear(32, 24), nn.GELU(), nn.Linear(24, 8))
        self.head = nn.Sequential(
            nn.Linear(8 + action_features, 96),
            nn.GELU(),
            nn.Linear(96, 64),
            nn.GELU(),
            nn.Linear(64, 4),
        )

    def encode(self, x):
        if self.mode == "tracked":
            return self.code(x)

        if self.mode in ("nudge", "pulse"):
            ix = 0 if self.mode == "nudge" else 1
            x = x[:, [ix, ix]]
        b, p, t, _ = x.shape
        f = self.frame(x).reshape(b * p, t, -1)
        if self.mode == "static":
            v = f[:, 0]
        elif self.mode == "pooled":
            v = f.mean(1)
        elif self.mode == "shared":
            v = torch.zeros_like(f[:, 0])
        elif self.mode == "endpoints":
            v = (f[:, 0] + f[:, -1]) / 2
        else:
            if self.mode == "shuffle":
                order = torch.rand(f.shape[:2]).argsort(1)
                f = f.gather(1, order[:, :, None].expand_as(f))
            v = self.gru(f)[1][0]
        return self.code(v.reshape(b, -1))

    def forward(self, x, act):
        z = self.encode(x)
        return self.head(
            torch.cat(
                [z[:, None].expand(-1, len(act), -1), act[None].expand(len(z), -1, -1)],
                -1,
            )
        )


def track(c):
    v = c.astype(np.int16)
    mask = (v[..., 2] - v[..., 0] > 50) & (v[..., 2] - v[..., 1] > 10)
    h, w = mask.shape[-2:]
    yy, xx = np.mgrid[:h, :w]
    mass = mask.sum((-2, -1)).clip(1)
    cx = (mask * xx).sum((-2, -1)) / mass
    cy = (mask * yy).sum((-2, -1)) / mass
    feats = []
    for trace in (cx, cy):
        vel = np.diff(trace, axis=2)
        feats.extend(
            [
                trace[:, :, 0],
                trace[:, :, -1] - trace[:, :, 0],
                np.ptp(trace, axis=2),
                vel.min(2),
                vel.max(2),
            ]
        )
    for x in (
        mass,
        (mask * (xx - cx[..., None, None]) ** 2).sum((-2, -1)) / mass,
        (mask * (yy - cy[..., None, None]) ** 2).sum((-2, -1)) / mass,
    ):
        feats.extend([x[:, :, 0], np.ptp(x, axis=2)])
    return np.stack(feats, -1).reshape(len(c), 32)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--probes", choices=("fixed", "varied"))
    args = parser.parse_args()
    mixed = args.mixed
    if args.probes and not mixed:
        parser.error("--probes uses the mixed-object bank")
    prefix = "mixed-" if mixed else ""
    source = np.load(D / ("mixed.npz" if mixed else "parking.npz"))
    test = np.load(D / ("mixed-fresh.npz" if mixed else "parking-transfer.npz"))
    # All 280 previous objects are source for this independent experiment.
    source_clips = source["clips"]
    test_clips = test["clips"]
    if args.probes:
        prefix = "pair-" + args.probes + "-"
        source_clips = np.load(D / "probes-source.npz")[args.probes]
        test_clips = np.load(D / "probes-fresh.npz")[args.probes]
    x = pixels(source_clips)
    obs = pixels(test_clips)
    pose = source["poses"]
    fam = source["objects"][:, 0]
    ang = pose[..., 2] * np.where(fam == 0, 2, 1)[:, None, None]
    target = np.concatenate(
        [pose[..., :2] * 10, np.cos(ang)[..., None], np.sin(ang)[..., None]], axis=-1
    )
    y = torch.FloatTensor(target.mean(1))
    mask = torch.FloatTensor(np.isin(fam, [0, 3, 4]))
    act = actions(SOURCE)
    qa = actions(NEW)
    truth = test["poses"]
    objs = test["objects"]
    f = objs[:, 0]
    if mixed:
        from mixed import menu

        def represent(fresh):
            rows = menu(fresh)
            return torch.cat(
                [
                    actions([a[1:] for a in rows]),
                    torch.FloatTensor([a[0] == "coast" for a in rows])[:, None],
                ],
                1,
            )

        act, qa = represent(False), represent(True)
    factor = np.where(f == 0, 2, 1)

    def distance(xy, a, goal):
        delta = np.angle(np.exp(1j * (a - factor[:, None] * goal[2]))) / factor[:, None]
        lever = 2000 * objs[:, 1, None] * np.isin(f, [0, 3, 4])[:, None]
        return np.hypot(
            np.linalg.norm(xy - goal[:2], axis=-1), lever * np.sin(delta / 2)
        )

    actual = np.stack(
        [
            np.stack(
                [
                    distance(
                        truth[:, r, :, :2] * 1000,
                        truth[:, r, :, 2] * factor[:, None],
                        g,
                    )
                    for g in GOALS
                ],
                1,
            )
            for r in range(2)
        ],
        1,
    )
    results = {}
    choices = {}
    individual = {}
    readout = {}
    features = track(source_clips)
    center = features.mean(0)
    scale = np.maximum(0.1, features.std(0))
    tx = torch.FloatTensor((features - center) / scale)
    tobs = torch.FloatTensor((track(test_clips) - center) / scale)
    for mode in (
        (
            "shared",
            "static",
            "pooled",
            "ordered",
            "shuffle",
            "endpoints",
            "tracked",
            "nudge",
            "pulse",
        )
        if mixed
        else (
            "shared",
            "static",
            "pooled",
            "ordered",
            "shuffle",
            "endpoints",
            "tracked",
        )
    ):
        if args.probes and mode not in ("static", "pooled", "ordered", "shuffle"):
            continue
        for seed in (31, 67):
            torch.manual_seed(seed)
            net = Forward(mode, act.shape[1])
            opt = torch.optim.AdamW(net.parameters(), lr=0.001)
            for _ in range(150):
                for j in torch.randperm(len(x)).split(32):
                    opt.zero_grad()
                    yp = net(tx[j] if mode == "tracked" else x[j], act)
                    loss = (
                        nn.functional.smooth_l1_loss(
                            yp[:, :, :2], y[j, :, :2], beta=0.15
                        )
                        + (
                            ((yp[:, :, 2:] - y[j, :, 2:]) ** 2).mean(-1) * mask[j, None]
                        ).mean()
                    )
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                yh = net(tobs if mode == "tracked" else obs, qa).numpy()
            if mode not in ("shared", "shuffle"):
                with torch.no_grad():
                    z = net.encode(tx if mode == "tracked" else x).numpy()
                    ztest = net.encode(tobs if mode == "tracked" else obs).numpy()
                obj = source["objects"]
                properties = np.stack(
                    [obj[:, 4] / np.minimum(obj[:, 2], obj[:, 3]), obj[:, 5]], -1
                )
                targets = np.stack(
                    [objs[:, 4] / np.minimum(objs[:, 2], objs[:, 3]), objs[:, 5]], -1
                )
                mean = z.mean(0)
                sd = np.maximum(0.01, z.std(0))
                h = (z - mean) / sd
                coef = np.linalg.solve(
                    h.T @ h + 2 * np.eye(h.shape[1]),
                    h.T @ (properties - properties.mean(0)),
                )
                estimate = (ztest - mean) / sd @ coef + properties.mean(0)
                readout[mode + str(seed)] = {
                    "ballast_sign_accuracy": np.mean(
                        (estimate[:, 0] > 0) == (targets[:, 0] > 0)
                    ),
                    "friction_level_accuracy": np.mean(
                        (estimate[:, 1] > 0.4) == (targets[:, 1] > 0.4)
                    ),
                }
                if mode == "ordered" and seed == 31:
                    torch.save(net.state_dict(), D / (prefix + "push-forward.pt"))
                    restored = Forward(mode, act.shape[1])
                    restored.load_state_dict(
                        torch.load(D / (prefix + "push-forward.pt"), weights_only=True)
                    )
                    with torch.no_grad():
                        assert torch.allclose(torch.FloatTensor(yh), restored(obs, qa))
            for label, index in [
                ("matched", np.arange(len(obs))),
                ("wrong_twin" if mixed else "wrong_load", np.arange(len(obs)) ^ 1),
            ]:
                e = yh[index]
                angle = np.arctan2(e[:, :, 3], e[:, :, 2])
                picks = np.stack(
                    [distance(e[:, :, :2] * 100, angle, g).argmin(1) for g in GOALS], 1
                )
                cost = np.take_along_axis(actual, picks[:, None, :, None], axis=-1)[
                    ..., 0
                ]
                name = f"{mode}{seed}_{label}"
                choices[name] = picks
                individual[name] = cost.mean((1, 2))
                selected = np.take_along_axis(
                    truth, picks[:, None, :, None].repeat(3, axis=-1), axis=2
                )
                poserr = np.linalg.norm(
                    selected[:, :, :, :2] * 1000 - np.array(GOALS)[None, None, :, :2],
                    axis=-1,
                )
                results[name] = {
                    "pose_mm": float(cost.mean()),
                    "position_mm": float(poserr.mean()),
                    "all_actions_xy_prediction_mm": float(
                        np.linalg.norm(
                            e[:, None, :, :2] * 100 - truth[..., :2] * 1000, axis=-1
                        ).mean()
                    ),
                    "per_shape": [float(cost[f == i].mean()) for i in range(5)],
                }
                factor_angle = np.where(
                    np.isin(f, [0, 3, 4])[:, None, None],
                    abs(
                        np.angle(
                            np.exp(
                                1j
                                * factor[:, None, None]
                                * (
                                    selected[:, :, :, 2]
                                    - np.array(GOALS)[None, None, :, 2]
                                )
                            )
                        )
                    )
                    / factor[:, None, None],
                    0,
                )
                results[name]["within_pose_fraction"] = float(
                    ((poserr <= 20) & (factor_angle <= np.deg2rad(20))).mean()
                )
                if mixed:
                    k = len(qa) // 2
                    results[name]["release_fraction"] = float((picks >= k).mean())
                    for family, lo, hi in [("direct", 0, k), ("release", k, 2 * k)]:
                        restricted = np.stack(
                            [
                                distance(e[:, :, :2] * 100, angle, g)[:, lo:hi].argmin(
                                    1
                                )
                                + lo
                                for g in GOALS
                            ],
                            1,
                        )
                        results[name][family + "_only_pose_mm"] = float(
                            np.take_along_axis(
                                actual, restricted[:, None, :, None], axis=-1
                            ).mean()
                        )
    for name, cost in individual.items():
        for ref in ("static31_matched", "pooled31_matched", "tracked31_matched"):
            if ref not in individual:
                continue
            d = (individual[ref] - cost).reshape(-1, 4).mean(1)
            results[name]["gain_ci_vs_" + ref] = np.percentile(
                np.random.default_rng(512).choice(d, (5000, len(d))).mean(1),
                [2.5, 97.5],
            ).tolist()
    picks = actual[:, ::-1].argmin(-1)
    results["other_repeat"] = {
        "pose_mm": float(np.take_along_axis(actual, picks[..., None], axis=-1).mean())
    }
    (D / (prefix + "latent.json")).write_text(json.dumps(readout, indent=2) + "\n")
    np.savez_compressed(D / (prefix + "transfer-choices.npz"), **choices)
    (D / (prefix + "transfer.json")).write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
