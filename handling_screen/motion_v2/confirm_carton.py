"""Fresh-bank check, predicting both terminal motion and goal cost for each stroke."""

from score import D, np, torch, pixels, Model, losses, json


def descriptors(clips):
    color = clips.astype("int16")
    mask = color[..., 2] - color[..., 0] > 50
    y, x = np.mgrid[:64, :64]
    count = mask.sum((-2, -1)).clip(1)
    mx = (x * mask).sum((-2, -1)) / count
    my = (y * mask).sum((-2, -1)) / count
    return np.stack(
        [
            mx[:, :, 0],
            my[:, :, 0],
            np.ptp(mx, axis=2),
            np.ptp(my, axis=2),
            mx[:, :, -1] - mx[:, :, 0],
            np.ptp(count, axis=2),
        ],
        -1,
    ).reshape(len(clips), -1)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bank", choices=("legacy", "drive", "drive-two"), default="legacy"
    )
    parser.add_argument("--goal", choices=("laydown", "upright"), default="laydown")
    args = parser.parse_args()
    src = np.load(D / "upright.npz")
    test = np.load(D / "upright-fresh.npz")
    n = 160
    clips = np.concatenate([src["clips"][:n], test["clips"]])
    x = pixels(clips)
    data = {k: np.concatenate([src[k][:n], test[k]]) for k in ("out", "objects")}
    prefix = "fresh" if args.bank == "legacy" else f"{args.bank}-{args.goal}"
    if args.bank != "legacy":
        bank = np.load(D / (args.bank + ".npz"))
        clips = bank["clips"]
        x = pixels(clips)
        data = {k: bank[k] for k in ("out", "objects")}
    costs, metrics = losses(args.goal, data)
    raw = data["out"]
    target = np.stack(
        [costs[:, :, 0], raw[..., 0], np.rad2deg(raw[..., 1]), raw[..., 1] > np.pi / 4],
        -1,
    ).mean(1)
    ntest = len(x) - n
    pred = {"shared": np.tile(target[:n].mean(0), (ntest, 1, 1))}
    f = descriptors(clips)
    f = (f - f[:n].mean(0)) / np.maximum(0.2, f[:n].std(0))
    idx = np.argsort(((f[n:, None] - f[None, :n]) ** 2).mean(-1))[:, :8]
    pred["simple_probe"] = target[idx].mean(1)
    for mode in ("static", "pooled", "ordered", "shuffled"):
        for seed in (31, 67):
            torch.manual_seed(seed)
            net = Model(mode, 2, target[0].size)
            yy = torch.FloatTensor(target[:n].reshape(n, -1))
            mu = yy.mean(0)
            sd = yy.std(0).clamp_min(0.10)
            opt = torch.optim.AdamW(net.parameters(), lr=0.0015)
            for _ in range(100):
                for j in torch.randperm(n).split(32):
                    opt.zero_grad()
                    loss = (net(x[j]) - (yy[j] - mu) / sd).square().mean()
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                pred[mode + str(seed)] = (
                    (net(x[n:]) * sd + mu).numpy().reshape(ntest, -1, 4)
                )
    out = {}
    choices = {}
    for name, estimate in pred.items():
        pick = estimate[:, :, 0].argmin(1)
        choices[name] = pick
        ix = np.arange(ntest)[:, None]
        rep = np.arange(2)

        def at(v):
            return v[n:][ix, rep, pick[:, None]]

        vals = at(costs[:, :, 0])
        gt = data["out"][n:]
        out[name] = {
            "pose_error_mm": vals.mean(),
            "position_mm": at(metrics["position_mm"][:, :, 0]).mean(),
            "within_pose": at(metrics["within_pose"][:, :, 0]).mean(),
            "all_actions_endpoint_mae_mm": abs(
                estimate[:, None, :, 1] - gt[..., 0]
            ).mean(),
            "all_actions_angle_mae_deg": abs(
                estimate[:, None, :, 2] - np.rad2deg(gt[..., 1])
            ).mean(),
            "all_actions_tip_brier": (
                (estimate[:, None, :, 3].clip(0, 1) - (gt[..., 1] > np.pi / 4)) ** 2
            ).mean(),
        }
    for name, pick in choices.items():
        base = choices["static31"]
        ci_samples = (
            (
                costs[n:][np.arange(ntest)[:, None], np.arange(2), 0, base[:, None]]
                - costs[n:][np.arange(ntest)[:, None], np.arange(2), 0, pick[:, None]]
            )
            .reshape(-1, 4, 2)
            .mean((1, 2))
        )
        out[name]["gain_ci_vs_static31"] = np.percentile(
            np.random.default_rng(407)
            .choice(ci_samples, (4000, len(ci_samples)))
            .mean(1),
            [2.5, 97.5],
        ).tolist()
    np.savez_compressed(D / (prefix + "-choices.npz"), **choices)
    (D / (prefix + ".json")).write_text(json.dumps(out, indent=2, default=float) + "\n")


if __name__ == "__main__":
    main()
