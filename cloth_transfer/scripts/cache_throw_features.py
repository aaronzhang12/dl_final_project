"""Cache the pinned ViT-S/14's features of pre-swing images and RGB-only probe clips."""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import numpy as np
import torch
from cloth_transfer.data.features import (PREPROCESSING, appearance, cache_key, file_hash,
                                          pool_tokens, preprocess)
from cloth_transfer.data.throws import digest, make_plan, probe_frames, read, save_new


def backbone(repo, weights, lock, device):
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"])
    if dirty or revision != lock["dino_commit"] or file_hash(weights) != lock["checkpoint_sha256"]:
        raise ValueError("DINOv2 source/weights do not match the pinned clean checkout.")
    os.environ["XFORMERS_DISABLED"] = "1"
    net = torch.hub.load(str(repo), "dinov2_vits14", source="local", pretrained=False)
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return net.to(device).requires_grad_(False).eval()


NEUTRAL = dict(brightness=1., contrast=1., saturation=1.)


@torch.inference_mode()
def store_features(paths, augmentation, output, net, device, representation, reusable):
    key = cache_key(dict(representation=representation, preprocessing=PREPROCESSING,
                         images=[file_hash(p) for p in paths], augmentation=augmentation))
    path = output / (key + ".npz")
    if not path.is_file():
        with tempfile.NamedTemporaryFile(dir=output, delete=False) as f:
            temporary = Path(f.name)
        try:
            if path.name in reusable:
                source, sha = reusable[path.name]
                if file_hash(source) != sha:
                    raise ValueError("Corrupt reusable features: " + str(source))
                shutil.copyfile(source, temporary)
            else:
                chunks = []
                for i in range(0, len(paths), 8):
                    batch = torch.stack([preprocess(p, augmentation) for p in paths[i:i+8]])
                    chunks.append(pool_tokens(net.forward_features(batch.to(device))).cpu().float().numpy())
                with temporary.open("wb") as handle:
                    np.savez_compressed(handle, features=np.concatenate(chunks))
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    with np.load(path, allow_pickle=False) as cache:
        arr = cache["features"]
        if arr.shape != (len(paths), 1920) or not np.isfinite(arr).all():
            raise ValueError("Corrupt cached features: " + str(path))
    return dict(path=path.name, sha256=file_hash(path))


def build_cache(index, output, net, device, representation, prior=None):
    from collections import Counter
    raw = read(index)
    output.mkdir(parents=True, exist_ok=True)
    seen = {}
    reusable = {}
    if prior:
        for ref in read(prior)["clips"]:
            name = ref["path"]
            if Path(name).name != name:
                raise ValueError("Invalid cache filename")
            reusable[name] = (prior.parent / name, ref["sha256"])

    def store(paths, augmentation):
        identity = (tuple(paths), tuple(sorted(augmentation.items())))
        if identity not in seen:
            seen[identity] = store_features(paths, augmentation, output, net, device, representation, reusable)
        return seen[identity]

    rows = [dict(row, image=store([row["image"]], NEUTRAL)) for row in raw["rows"]]
    clips = []
    for c in raw["clips"]:
        # Each training pair has independent clip-constant appearance transformations.
        aug_seed = int(digest([c["material"], c["kind"], c["pair"]])[:12], 16)
        ref = store(c["paths"], appearance(aug_seed) if c["split"] == "train" else NEUTRAL)
        clips.append(dict(material_id=c["material"], split=c["split"], probe=c["kind"],
                          repeat=c["pair"], episode_id="%s/%s/%s" % (c["material"], c["pair"], c["kind"]), **ref))
    name = raw["partition"]
    encoder_index = output / (name + "-probes.json")
    clip_index = dict(representation=representation, plan_hash=raw["plan_hash"], records=clips)
    # Re-running a finished extraction may reuse an identical index.
    for dest, value in [(encoder_index, clip_index),
                        (output / (name + ".json"),
                         dict(plan=raw["plan"], plan_hash=raw["plan_hash"], partition=name,
                              representation=representation, probe_protocol=raw["probe_protocol"],
                              dataset_sha256=file_hash(index), rows=rows, clips=clips,
                              probe_index_sha256=digest(clip_index)))]:
        if dest.exists() and read(dest) != value:
            raise ValueError("Different index already exists in cache directory: " + str(dest))
        if not dest.exists():
            save_new(dest, value)
    print(name, dict(Counter(r["split"] for r in rows)), "throws;", len(clips), "clips")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--index", type=Path)
    group.add_argument("--pilot-pair", type=Path, help="Precache a real pilot lift/pull pair before throws arrive")
    p.add_argument("--material", choices=("firm", "bend_soft"), default="firm")
    p.add_argument("--reuse-pair", type=Path, help="Previously generated pair.json")
    for arg in ("output", "dino-repo", "weights"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    lock = read(PROJECT / "containers/throw_learning.lock.json")
    net = backbone(a.dino_repo, a.weights, lock, a.device)
    representation = dict(checkpoint=lock["checkpoint_sha256"], revision=lock["dino_commit"],
                          preprocessing=PREPROCESSING)
    if a.pilot_pair:
        a.output.mkdir(parents=True, exist_ok=True)
        stiffness = make_plan(True)["materials"][a.material]["stiffness"]
        clips = []
        for kind in ("lift", "pull"):
            paths, protocol = probe_frames(a.pilot_pair/kind, kind, stiffness)
            ref = store_features(paths, NEUTRAL, a.output, net, a.device, representation, {})
            clips.append(dict(kind=kind, command_hash=protocol[0], frames=len(paths), **ref))
        record = dict(material=a.material, source=str(a.pilot_pair.resolve()), representation=representation, clips=clips)
        dest = a.output/"pair.json"
        if not dest.exists():
            save_new(dest, record)
        elif read(dest) != record:
            raise ValueError("A different pair already occupies this directory.")
        print(dest)
    else:
        build_cache(a.index, a.output, net, a.device, representation, a.reuse_pair)


if __name__ == "__main__":
    main()
