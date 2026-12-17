"""Train Stage A on paired source probes; never load test records."""

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--record-collapse", action="store_true",
                        help="Record a failed variance check and continue the baseline comparison")
    args = parser.parse_args()
    if not 1 <= args.epochs <= 100 or args.patience < 1:
        parser.error("Use 1..100 epochs and positive patience.")
    import numpy as np
    import torch
    from cloth_transfer.data.features import file_hash
    from cloth_transfer.models.material_encoder import MaterialEncoder, vicreg

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.manual_seed(args.seed)
    generator = random.Random(args.seed)
    index = json.loads(args.cache_index.read_text())
    groups = {"train": {}, "validation": {}}
    owners = {}
    for record in index["records"]:
        split, material, probe = record["split"], record["material_id"], record["probe"]
        if split not in groups or probe not in ("lift", "pull"):
            raise ValueError("Training index may contain only train/validation lift/pull records.")
        if material in owners and owners[material] != split:
            raise ValueError("Material leakage between train and validation.")
        owners[material] = split
        path = (args.cache_index.parent / record["path"]).resolve()
        if args.cache_index.parent.resolve() not in path.parents or file_hash(path) != record["sha256"]:
            raise ValueError("Unsafe or corrupt cache file.")
        with np.load(path, allow_pickle=False) as cache:
            values = cache["features"]
            if values.shape != (32, 1920) or not np.isfinite(values).all():
                raise ValueError("Invalid feature tensor.")
            features = torch.from_numpy(values.copy()).float()
        groups[split].setdefault(material, {"lift": [], "pull": []})[probe].append((record["episode_id"], features))
    for split in groups:
        if len(groups[split]) < 2 or any(not pair[probe] for pair in groups[split].values() for probe in ("lift", "pull")):
            raise ValueError("Each split needs at least two distinct materials, each with both probes.")
        for pair in groups[split].values():
            for probe in pair:
                pair[probe].sort(key=lambda item: item[0])
    args.output.mkdir(parents=True, exist_ok=False)
    model = MaterialEncoder().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    history, best, waiting = [], float("inf"), 0
    for epoch in range(args.epochs):
        model.train()
        materials = list(groups["train"])
        generator.shuffle(materials)
        chunks = [materials[start:start + 16] for start in range(0, len(materials), 16)]
        if len(chunks) > 1 and len(chunks[-1]) == 1:
            chunks[-2].extend(chunks.pop())
        train_losses = []
        for chunk in chunks:
            tensors = [torch.stack([generator.choice(groups["train"][material][probe])[1] for material in chunk]).to(args.device)
                       for probe in ("lift", "pull")]
            optimizer.zero_grad()
            loss, metrics = vicreg(model(tensors[0]), model(tensors[1]))
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss.")
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            tensors = [torch.stack([pair[probe][0][1] for pair in groups["validation"].values()]).to(args.device)
                       for probe in ("lift", "pull")]
            loss, metrics = vicreg(model(tensors[0]), model(tensors[1]))
        row = {"epoch": epoch, "train_loss": sum(train_losses) / len(train_losses),
               "validation_loss": float(loss), **{key: float(value) for key, value in metrics.items()}}
        history.append(row)
        (args.output / "history.json").write_text(json.dumps(history, indent=2, allow_nan=False) + "\n")
        print(json.dumps(row), flush=True)
        eligible = row["minimum_std"] >= 0.1
        if eligible and float(loss) < best:
            best, waiting = float(loss), 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "seed": args.seed,
                        "cache_index_sha256": file_hash(args.cache_index), "cache_provenance": index,
                        "architecture": "1920-64-GRU64-8", "minimum_std_gate": 0.1,
                        "validation": row}, args.output / "encoder.pt")
        else:
            waiting += 1
        if waiting >= args.patience:
            break
    if not (args.output / "encoder.pt").exists():
        if args.record_collapse:
            print("No encoder met the validation variance gate. See history.json.", flush=True)
            return
        raise RuntimeError("No noncollapsed checkpoint met the preliminary 0.1 std gate; inspect history, do not deploy.")
    print("Saved source-only encoder. Freeze it before downstream training; no test data evaluated.")


if __name__ == "__main__":
    main()
