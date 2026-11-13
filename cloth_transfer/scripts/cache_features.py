"""Extract train/validation features with an explicit pinned official DINOv2 checkout."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--rgb-root", type=Path, required=True)
    parser.add_argument("--dino-repo", type=Path, required=True)
    parser.add_argument("--dino-commit", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--allow-draft", action="store_true")
    args = parser.parse_args()
    if sys.version_info < (3, 10):
        parser.error("Pinned DINOv2 requires Python >=3.10; use the Python 3.11 learning environment.")
    import numpy as np
    import torch
    from cloth_transfer.data.features import PREPROCESSING, appearance, cache_key, encode_clip, file_hash
    from cloth_transfer.data.splits import validate_splits

    dataset = json.loads(args.dataset.read_text())
    validate_splits(dataset)
    if dataset["status"] != "frozen" and not args.allow_draft:
        parser.error("Freeze the dataset after pilot review, or explicitly opt into draft debugging.")
    if file_hash(args.checkpoint) != args.checkpoint_sha256:
        parser.error("Checkpoint hash mismatch.")
    def git(*arguments):
        return subprocess.check_output(["git", "-C", str(args.dino_repo), *arguments], text=True).strip()
    if git("rev-parse", "HEAD") != args.dino_commit or git("status", "--porcelain", "--untracked-files=no"):
        parser.error("DINOv2 checkout must be clean and match the explicit commit.")
    if git("remote", "get-url", "origin").removesuffix(".git") != "https://github.com/facebookresearch/dinov2":
        parser.error("Use the official HTTPS DINOv2 source checkout.")
    os.environ["XFORMERS_DISABLED"] = "1"
    model = torch.hub.load(str(args.dino_repo), "dinov2_vits14", source="local", pretrained=False)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True), strict=True)
    model.to(args.device).eval().requires_grad_(False)
    args.output.mkdir(parents=True, exist_ok=True)
    materials = {item["material_id"]: item for item in dataset["materials"]}
    records = []
    episode_ids = set()
    for item in dataset["episodes"]:
        material = materials[item["material_id"]]
        if item["split"] != material["split"] or item["episode_id"] in episode_ids:
            raise ValueError("Split leakage or duplicate episode.")
        episode_ids.add(item["episode_id"])
        if item["split"] == "test":
            continue
        episode = (args.rgb_root / item["directory"]).resolve()
        if args.rgb_root.resolve() not in episode.parents:
            raise ValueError("Episode path escapes dataset root.")
        manifest = json.loads((episode / "manifest.json").read_text())
        settings = manifest["settings"]
        if ([settings[key] for key in ("stretch_stiffness", "bend_stiffness", "shear_stiffness")] != material["stiffness"]
                or not manifest.get("valid") or manifest["probe"] != item["probe"]
                or manifest.get("model_input_policy") != "ordered_rgb_only_no_commands_or_metadata"):
            raise ValueError("Episode identity, validity, or input policy mismatch.")
        frames = manifest["frames"]
        times = [frame["time"] for frame in frames]
        if len(times) != 32 or times != sorted(set(times)) or times[0] != 0 or times[-1] != 1.8:
            raise ValueError("Invalid capture schedule.")
        paths = [(episode / frame["path"]).resolve() for frame in frames]
        if any(episode not in path.parents for path in paths):
            raise ValueError("Frame path escapes episode.")
        if json.loads((episode / "model_frames.json").read_text()) != {"rgb_frames": [frame["path"] for frame in frames]}:
            raise ValueError("RGB allowlist mismatch.")
        augmentation = appearance(item["appearance_seed"])
        metadata = {"schema_version": 1, "dataset_sha256": file_hash(args.dataset),
                    "episode_id": item["episode_id"], "checkpoint_sha256": args.checkpoint_sha256,
                    "dino_commit": args.dino_commit, "preprocessing": PREPROCESSING,
                    "augmentation": augmentation, "image_hashes": [file_hash(path) for path in paths]}
        key = cache_key(metadata)
        destination = args.output / (key + ".npz")
        if not destination.exists():
            features = encode_clip(model, paths, augmentation, args.device)
            temporary = destination.with_suffix(".tmp")
            with temporary.open("wb") as handle:
                np.savez_compressed(handle, features=features)
            temporary.replace(destination)
            destination.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
        if json.loads(destination.with_suffix(".json").read_text()) != metadata:
            raise ValueError("Feature cache metadata mismatch.")
        with np.load(destination, allow_pickle=False) as cache:
            if cache.files != ["features"] or cache["features"].shape != (32, 1920) or not np.isfinite(cache["features"]).all():
                raise ValueError("Corrupt feature cache.")
        records.append({key: item[key] for key in ("episode_id", "material_id", "split", "probe", "repeat", "appearance_seed")})
        records[-1].update(path=destination.name, sha256=file_hash(destination), cache_key=key)
    index = {"schema_version": 1, "dataset_sha256": file_hash(args.dataset),
             "preprocessing": PREPROCESSING, "checkpoint_sha256": args.checkpoint_sha256,
             "dino_commit": args.dino_commit, "records": records}
    temporary = args.output / "index.tmp"
    temporary.write_text(json.dumps(index, indent=2) + "\n")
    temporary.replace(args.output / "index.json")
    print(args.output / "index.json")


if __name__ == "__main__":
    main()
