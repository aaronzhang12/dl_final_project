"""Frozen DINOv2 cache primitives; no simulator metadata enters the network."""

import hashlib
import json
import math
import random

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.nn import functional as functional


PREPROCESSING = {"version": 1, "resize": [224, 224], "resampling": "bicubic",
                 "crop": "none", "pooling": "cls_plus_row_major_2x2_patch_means",
                 "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
                 "augmentation": "clip_constant_brightness_contrast_saturation_v1"}


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pool_tokens(outputs):
    classes, patches = outputs["x_norm_clstoken"], outputs["x_norm_patchtokens"]
    side = math.isqrt(patches.shape[1])
    if classes.shape != (len(patches), 384) or patches.shape[-1] != 384 or side * side != patches.shape[1]:
        raise ValueError("Expected ViT-S/14 384-D tokens on a square patch grid.")
    grid = patches.reshape(len(patches), side, side, 384).permute(0, 3, 1, 2)
    pooled = functional.adaptive_avg_pool2d(grid, (2, 2)).permute(0, 2, 3, 1).flatten(1)
    return torch.cat((classes, pooled), dim=1)


def appearance(seed):
    generator = random.Random(seed)
    return {"brightness": generator.uniform(0.75, 1.25), "contrast": generator.uniform(0.8, 1.2),
            "saturation": generator.uniform(0.4, 1.4)}


def preprocess(path, augmentation):
    with Image.open(path) as source:
        if source.width != source.height:
            raise ValueError("The fixed camera must produce square images; do not silently distort.")
        image = source.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
        for key, enhancer in (("brightness", ImageEnhance.Brightness), ("contrast", ImageEnhance.Contrast),
                              ("saturation", ImageEnhance.Color)):
            image = enhancer(image).enhance(augmentation[key])
        values = torch.from_numpy(np.array(image, dtype=np.float32) / 255).permute(2, 0, 1)
    mean = torch.tensor(PREPROCESSING["mean"])[:, None, None]
    std = torch.tensor(PREPROCESSING["std"])[:, None, None]
    return (values - mean) / std


def cache_key(metadata):
    return hashlib.sha256(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@torch.inference_mode()
def encode_clip(model, paths, augmentation, device, batch_size=8):
    if len(paths) != 32:
        raise ValueError("Require exactly 32 ordered model RGB frames.")
    model.eval()
    model.requires_grad_(False)
    pieces = []
    for start in range(0, len(paths), batch_size):
        frames = torch.stack([preprocess(path, augmentation) for path in paths[start:start + batch_size]]).to(device)
        pieces.append(pool_tokens(model.forward_features(frames)).cpu())
    features = torch.cat(pieces)
    if features.shape != (32, 1920) or not torch.isfinite(features).all():
        raise ValueError("Invalid frozen visual features.")
    return features.numpy()
