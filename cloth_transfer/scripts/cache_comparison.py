"""Cache an explicit RGB-only comparison manifest using pinned official DINOv2."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import torch
from PIL import Image
from cloth_transfer.data.features import PREPROCESSING, appearance, cache_key, file_hash, pool_tokens, preprocess
from cloth_transfer.data.learning import ACTION_FIELDS


def validate_manifest(manifest):
    if manifest.get("schema_version") != 1 or manifest.get("status") != "reviewed":
        raise ValueError("Require reviewed comparison manifest v1")
    owners, contexts, schedule = {}, {}, None
    for context in manifest["contexts"]:
        split, material = context["split"], context["material_id"]
        if split not in ("train", "validation") or owners.setdefault(material, split) != split:
            raise ValueError("Material split leakage or test access")
        key = (material, context["context_id"])
        if key in contexts:
            raise ValueError("Duplicate context")
        contexts[key] = context
        if context["image"]["time"] > context["task_start_time"]:
            raise ValueError("Post-motion image leakage")
        if context["image"]["crop"] not in (None, [0, 30, 480, 510]):
            raise ValueError("Only raw square RGB or the fixed annotation-free top panel")
        for probe in ("lift", "pull"):
            record = context["probes"][probe]
            if record["stiffness"] != context["stiffness"] or record["protocol_sha256"] != manifest["probe_protocol_sha256"][probe]:
                raise ValueError("Mismatched probe material/protocol")
            if any(set(frame) != {"path", "sha256", "time"} for frame in record["frames"]):
                raise ValueError("Probe frame allowlist violation")
            times = [frame["time"] for frame in record["frames"]]
            if schedule is not None and schedule != times:
                raise ValueError("Probe sampling differs across clips")
            schedule = times
            if len(times) != 32 or times != sorted(set(times)) or times[0] != 0 or times[-1] != 1.8:
                raise ValueError("Require fixed 32-frame, 1.8-second clips")
    ids = set()
    for row in manifest["folds"]:
        if row["episode_id"] in ids:
            raise ValueError("Duplicate fold")
        ids.add(row["episode_id"])
        if (row["material_id"], row["context_id"]) not in contexts or len(row["action"]) != len(ACTION_FIELDS):
            raise ValueError("Unknown context or action schema")
        if not np.isfinite(row["action"]).all() or not np.isfinite(row["quality"]):
            raise ValueError("Nonfinite labels/actions")
    return contexts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "rgb-root", "dino-repo", "checkpoint", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--dino-commit", required=True)
    p.add_argument("--checkpoint-sha256", required=True)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if sys.version_info < (3, 10):
        p.error("Pinned DINOv2 requires Python >=3.10; use the Python 3.11 learning environment.")
    manifest = json.loads(a.manifest.read_text())
    contexts = validate_manifest(manifest)
    def git(*args):
        return subprocess.check_output(["git", "-C", str(a.dino_repo), *args], text=True).strip()
    if git("rev-parse", "HEAD") != a.dino_commit or git("status", "--porcelain"):
        raise ValueError("Require clean pinned DINO checkout")
    if git("remote", "get-url", "origin").removesuffix(".git") != "https://github.com/facebookresearch/dinov2" or file_hash(a.checkpoint) != a.checkpoint_sha256:
        raise ValueError("DINO source/checkpoint provenance mismatch")
    os.environ["XFORMERS_DISABLED"] = "1"
    backbone = torch.hub.load(str(a.dino_repo), "dinov2_vits14", source="local", pretrained=False)
    backbone.load_state_dict(torch.load(a.checkpoint, map_location="cpu", weights_only=True), strict=True)
    backbone.to(a.device).eval().requires_grad_(False)
    a.output.mkdir(parents=True, exist_ok=False)
    def image_features(record, augmentation):
        path = (a.rgb_root/record["path"]).resolve()
        if a.rgb_root.resolve() not in path.parents or file_hash(path) != record["sha256"]:
            raise ValueError("Unsafe or changed RGB")
        # Crop is fixed before learning; exclude timestamps, commands and side panel.
        crop = record.get("crop")
        if crop:
            with Image.open(path) as image:
                if image.size != (960, 660):
                    raise ValueError("Unexpected diagnostic composite layout")
                temporary = a.output/"rgb-crop.png"
                image.crop(crop).save(temporary)
            path = temporary
        with torch.inference_mode():
            result = pool_tokens(backbone.forward_features(preprocess(path, augmentation)[None].to(a.device))).cpu().numpy()[0]
        if result.shape != (1920,) or not np.isfinite(result).all():
            raise ValueError("Invalid DINO features")
        if crop:
            temporary.unlink()
        return result
    cached, probe_records = {}, []
    for (material, context_id), context in contexts.items():
        probes = []
        for probe in ("lift", "pull"):
            spec = context["probes"][probe]
            aug = appearance(spec["appearance_seed"])
            values = np.stack([image_features(frame, aug) for frame in spec["frames"]])
            probes.append(values)
            name = cache_key({"material": material, "context": context_id, "probe": probe})
            path = a.output/(name+".npz")
            np.savez_compressed(path, features=values)
            probe_records.append({"episode_id": name, "material_id": material, "split": context["split"],
                                  "probe": probe, "path": path.name, "sha256": file_hash(path)})
        image = image_features(context["image"], appearance(context["appearance_seed"]))
        name = cache_key({"material": material, "context": context_id})
        path = a.output/(name+".npz")
        np.savez_compressed(path, image=image, probes=np.stack(probes))
        cached[(material, context_id)] = {"path": path.name, "sha256": file_hash(path), "split": context["split"]}
    provenance = {"schema_version": 1, "manifest_sha256": file_hash(a.manifest), "dino_commit": a.dino_commit,
                  "checkpoint_sha256": a.checkpoint_sha256, "preprocessing": PREPROCESSING,
                  "observation_policy": "same_pre_motion_top_RGB_per_context_no_overlays",
                  "purpose": manifest["purpose"]}
    (a.output/"probe-index.json").write_text(json.dumps(dict(provenance, records=probe_records), indent=2))
    folds = [dict(row, **cached[(row["material_id"], row["context_id"])]) for row in manifest["folds"]]
    (a.output/"fold-index.json").write_text(json.dumps(dict(provenance, action_fields=list(ACTION_FIELDS), records=folds), indent=2))


if __name__ == "__main__":
    main()
