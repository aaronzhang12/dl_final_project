from feeder import D, np, material, sim
from itertools import combinations
import sys
import json

sys.path.insert(0, str(D.parent))
from granular_learn import torch
from score import Model, pixels


def main():
    raw = np.load(D / "feeder.npz")["clips"]
    n = 144
    y = np.array(
        [
            [
                [
                    sim(
                        material(1000 + j),
                        81023 + 5 * j + r,
                        "flow",
                        a,
                        240 if j < n else 360,
                    )[1]
                    for a in (20, 28, 36)
                ]
                for r in range(4)
            ]
            for j in range(len(raw))
        ]
    )
    np.save(D / "throughput.npy", y)
    x = pixels(raw)
    target = torch.FloatTensor(y.mean(1))
    res = {}
    for count in (1, 2, 3):
        for ix in combinations(range(3), count):
            name = "+".join(["tap", "rock", "rake"][i] for i in ix)
            for mode in (
                ("ordered", "static", "pooled", "shuffled")
                if count == 3
                else ("ordered",)
            ):
                for seed in (31, 67):
                    torch.manual_seed(seed)
                    net = Model(mode, count, 3)
                    opt = torch.optim.AdamW(net.parameters(), lr=0.0015)
                    ins = x[:, list(ix)]
                    for _ in range(90):
                        for j in torch.randperm(n).split(32):
                            opt.zero_grad()
                            loss = (net(ins[j]).sigmoid() - target[j]).square().mean()
                            loss.backward()
                            opt.step()
                    with torch.no_grad():
                        pr = net(ins[n:]).sigmoid().numpy()
                    err = abs(pr - y[n:].mean(1))
                    res[f"{name}_{mode}{seed}"] = {
                        "mae_pp": 100 * err.mean(),
                        "by_width": (100 * err.mean(0)).tolist(),
                    }
    (D / "throughput.json").write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
