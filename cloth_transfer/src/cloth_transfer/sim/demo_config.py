"""Validation for exploratory demos, not calibrated physical ranges."""

import math


def validate_drape_config(config):
    for key in ("rail_center", "camera_angle"):
        values = config.get(key, [])
        if len(values) != 3 or not all(math.isfinite(value) for value in values):
            raise ValueError(key + " requires three finite coordinates.")
    for key in ("rail_radius", "rail_half_length", "release_height"):
        value = config.get(key, 0)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(key + " must be positive and finite.")
    if not math.isfinite(config.get("release_offset_x", math.nan)):
        raise ValueError("release_offset_x must be finite.")


def validate_config(config):
    if config.get("schema_version") != 1:
        raise ValueError("Expected demo schema_version 1.")
    if not math.isfinite(config.get("start_offset_x", 0.0)):
        raise ValueError("The starting cloth offset must be finite.")
    if "camera_position" in config:
        position = config["camera_position"]
        if len(position) != 3 or not all(math.isfinite(value) for value in position) or position[1] <= 0:
            raise ValueError("Camera position must be a finite 3D coordinate above the ground.")
    for key, low, high in (("image_size", 64, 1024), ("settle_steps", 1, 1000),
                           ("record_every", 1, 100), ("seed", 0, 2 ** 32 - 1)):
        value = config[key]
        if type(value) is not int or not low <= value <= high:
            raise ValueError("Invalid demo setting: " + key)
    size = config["cloth_size"]
    if len(size) != 2 or any(type(value) is not int or not 8 <= value <= 64 for value in size) or size[0] % 2:
        raise ValueError("Demo cloth dimensions must be 8..64; fold dimension must be even.")
    for key in ("stretch_stiffness", "bend_stiffness", "shear_stiffness"):
        if not math.isfinite(config[key]) or not 0 < config[key] <= 1:
            raise ValueError("Demo stiffness must be in (0, 1]: " + key)
    if not math.isfinite(config["mass"]) or not 0 < config["mass"] <= 2:
        raise ValueError("Demo mass must be in (0, 2].")
    if not math.isfinite(config["lift_height"]) or not 0 < config["lift_height"] <= 0.3:
        raise ValueError("Demo lift height must be in (0, 0.3].")
    return config
