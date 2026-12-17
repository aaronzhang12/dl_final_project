"""Strict Stage B cache contract. Labels remain separate from network arguments."""
import json
from pathlib import Path
import numpy as np
import torch
from cloth_transfer.data.features import file_hash

# Constant hang height, folding arc, fold duration and settling are protocol fields.
ACTION_FIELDS = ("transition_x", "transition_height", "lay_duration",
                 "lay_offset1_x", "lay_offset1_y", "lay_offset1_z",
                 "lay_offset2_x", "lay_offset2_y", "lay_offset2_z")


def action_vector(case):
    return [case["transition_x"], case["transition_height"], case["lay_duration"]] + list(case.get("lay_offset1", [0, 0, 0])) + list(case.get("lay_offset2", [0, 0, 0]))


def load_fold_cache(index_path):
    index_path = Path(index_path)
    index = json.loads(index_path.read_text())
    if index.get("action_fields") != list(ACTION_FIELDS):
        raise ValueError("Action schema mismatch")
    owners, ids, contexts, groups = {}, set(), {}, {"train": [], "validation": []}
    for row in index["records"]:
        split, material = row["split"], row["material_id"]
        if split not in groups:
            raise ValueError("Only train/validation folds may enter training")
        if owners.setdefault(material, split) != split:
            raise ValueError("Material split leakage")
        if row["episode_id"] in ids:
            raise ValueError("Duplicate episode")
        ids.add(row["episode_id"])
        path = (index_path.parent / row["path"]).resolve()
        if index_path.parent.resolve() not in path.parents or file_hash(path) != row["sha256"]:
            raise ValueError("Unsafe or corrupt cache")
        with np.load(path, allow_pickle=False) as cache:
            if set(cache.files) != {"image", "probes"}:
                raise ValueError("RGB feature allowlist violation")
            image, probes = cache["image"].copy(), cache["probes"].copy()
        action = np.asarray(row["action"], dtype=np.float32)
        if image.shape != (1920,) or probes.shape != (2, 32, 1920) or action.shape != (len(ACTION_FIELDS),):
            raise ValueError("Invalid feature/action shape")
        if not all(np.isfinite(x).all() for x in (image, probes, action, row["quality"])):
            raise ValueError("Nonfinite training record")
        key = (material, row["context_id"])
        # Every candidate in a comparison sees the SAME observation and probes.
        signature = (image.tobytes(), probes.tobytes())
        if key in contexts and contexts[key] != signature:
            raise ValueError("Candidate-dependent observation leakage")
        contexts[key] = signature
        groups[split].append(dict(row, image=torch.from_numpy(image).float(),
                                  probes=torch.from_numpy(probes).float()))
    if any(not values for values in groups.values()):
        raise ValueError("Both material-disjoint splits are required")
    return index, groups
