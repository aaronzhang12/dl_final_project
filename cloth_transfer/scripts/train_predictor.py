"""Matched Stage B training on frozen RGB caches; no Slurm submission."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from cloth_transfer.data.features import file_hash
from cloth_transfer.data.learning import load_fold_cache, ACTION_FIELDS
from cloth_transfer.models.material_encoder import MaterialEncoder
from cloth_transfer.models.quality_predictor import QualityPredictor
from cloth_transfer.evaluation.selection import selection_metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-index", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--method", choices=("image_only", "probe_gru", "pooled_video"), required=True)
    p.add_argument("--encoder", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if not 1 <= a.epochs <= 100 or a.patience < 1:
        p.error("Bound epochs to 1..100 and patience > 0")
    index, groups = load_fold_cache(a.cache_index)
    torch.manual_seed(a.seed)
    encoder = None
    if a.method == "probe_gru":
        if not a.encoder:
            p.error("probe_gru requires a noncollapsed source encoder")
        checkpoint = torch.load(a.encoder, map_location="cpu", weights_only=True)
        if checkpoint["validation"]["minimum_std"] < .1:
            raise ValueError("Collapsed Stage A checkpoint")
        if not index.get("synthetic_fixture", False):
            for key in ("dino_commit", "checkpoint_sha256", "preprocessing"):
                if key not in index or checkpoint["cache_provenance"].get(key) != index[key]:
                    raise ValueError("Stage A/Stage B backbone or preprocessing mismatch")
        owners = {r["material_id"]: split for split, rows in groups.items() for r in rows}
        for record in checkpoint["cache_provenance"]["records"]:
            if record["split"] not in ("train", "validation") or (record["material_id"] in owners and owners[record["material_id"]] != record["split"]):
                raise ValueError("Stage A/Stage B split leakage")
        encoder = MaterialEncoder().to(a.device)
        encoder.load_state_dict(checkpoint["model"])
        encoder.eval().requires_grad_(False)
    tensors = {}
    for split, rows in groups.items():
        tensors[split] = {"image": torch.stack([r["image"] for r in rows]).to(a.device),
                          "probes": torch.stack([r["probes"] for r in rows]).to(a.device),
                          "action": torch.tensor([r["action"] for r in rows], device=a.device),
                          "quality": torch.tensor([r["quality"] for r in rows], device=a.device)}
        with torch.no_grad():
            probes = tensors[split]["probes"]
            tensors[split]["material"] = encoder(probes.flatten(0, 1)).reshape(-1, 2, 8).mean(1) if encoder else probes.new_zeros((len(rows), 8))
    mean = tensors["train"]["action"].mean(0)
    std = tensors["train"]["action"].std(0, unbiased=False).clamp_min(1e-6)
    for t in tensors.values():
        t["action"] = (t["action"] - mean) / std
    if encoder:
        # Equal weight per source material, regardless of fold count.
        unique = sorted({r["material_id"] for r in groups["train"]})
        vectors = torch.stack([tensors["train"]["material"][[i for i,r in enumerate(groups["train"]) if r["material_id"] == m]].mean(0) for m in unique])
        zmean, zstd = vectors.mean(0), vectors.std(0, unbiased=False).clamp_min(1e-6)
        for t in tensors.values():
            t["material"] = (t["material"] - zmean) / zstd
    else:
        zmean, zstd = torch.zeros(8, device=a.device), torch.ones(8, device=a.device)
    candidates = sorted({r["candidate_id"] for r in groups["train"]})
    shared = max(candidates, key=lambda c: sum(r["quality"] for r in groups["train"] if r["candidate_id"] == c)/sum(r["candidate_id"] == c for r in groups["train"]))
    model = QualityPredictor(len(ACTION_FIELDS), a.method).to(a.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    a.output.mkdir(parents=True, exist_ok=False)
    history, best, waiting = [], float("inf"), 0
    def predict(t, indices):
        return model(t["image"][indices], t["action"][indices], t["material"][indices], t["probes"][indices])
    # Validate the complete measured grids before optimizing anything.
    for split in groups:
        selection_metrics(groups[split], [0]*len(groups[split]), shared)
    for epoch in range(a.epochs):
        model.train()
        t = tensors["train"]
        for indices in torch.randperm(len(groups["train"]), device=a.device).split(32):
            optimizer.zero_grad()
            loss = (predict(t, indices)-t["quality"][indices]).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            t = tensors["validation"]
            predictions = predict(t, slice(None))
            mse = float((predictions-t["quality"]).square().mean())
        report = selection_metrics(groups["validation"], predictions.cpu().tolist(), shared)
        row = {"epoch": epoch, "validation_mse": mse, "selection": report}
        history.append(row)
        (a.output/"history.json").write_text(json.dumps(history, indent=2, allow_nan=False))
        if mse < best:
            best, waiting = mse, 0
            torch.save({"model": model.state_dict(), "method": a.method, "action_fields": list(ACTION_FIELDS),
                        "action_mean": mean.cpu(), "action_std": std.cpu(), "material_mean": zmean.cpu(), "material_std": zstd.cpu(),
                        "seed": a.seed, "epoch": epoch, "validation": row, "shared_action": shared,
                        "cache_sha256": file_hash(a.cache_index), "encoder_sha256": file_hash(a.encoder) if encoder else None,
                        "synthetic_fixture": index.get("synthetic_fixture", False)}, a.output/"predictor.pt")
        else:
            waiting += 1
        if waiting >= a.patience:
            break
    print(a.output/"predictor.pt")


if __name__ == "__main__":
    main()
