"""Python 3.6-compatible adapter for the source-pinned visual feasibility demo."""

from copy import deepcopy

import numpy as np
import pyflex
from softgym.envs.cloth_fold import ClothFoldEnv


class DemoClothEnv(ClothFoldEnv):
    def __init__(self, settings, headless=True):
        self.settings = settings
        super().__init__(observation_mode="key_point", action_mode="picker", num_picker=2,
                         picker_radius=0.015, render_mode="cloth", action_repeat=1,
                         horizon=10000, num_variations=1, deterministic=True,
                         use_cached_states=False, save_cached_states=False,
                         render=True, headless=headless, camera_width=settings["image_size"],
                         camera_height=settings["image_size"])

    def get_default_config(self):
        config = super().get_default_config()
        config["ClothSize"] = list(self.settings["cloth_size"])
        config["ClothStiff"] = [self.settings["stretch_stiffness"],
                                self.settings["bend_stiffness"], self.settings["shear_stiffness"]]
        config["mass"] = self.settings["mass"]
        config["flip_mesh"] = 1
        if "camera_position" in self.settings:
            config["camera_params"][config["camera_name"]]["pos"] = list(self.settings["camera_position"])
        if "camera_angle" in self.settings:
            config["camera_params"][config["camera_name"]]["angle"] = list(self.settings["camera_angle"])
        return config

    def generate_env_variation(self, num_variations=1, **kwargs):
        config = self.get_default_config()
        self.set_scene(config)
        self.update_camera(config["camera_name"], config["camera_params"][config["camera_name"]])
        positions = pyflex.get_positions().reshape(-1, 4)
        positions[:, :3] = self._get_flat_pos()
        pyflex.set_positions(positions.flatten())
        pyflex.set_velocities(np.zeros((len(positions), 3), dtype=np.float32).flatten())
        for step in range(self.settings["settle_steps"]):
            pyflex.step()
        return [deepcopy(config)], [deepcopy(self.get_state())]

    def reset_canonical(self):
        self.reset(config_id=0)
        offset_x = self.settings.get("start_offset_x", 0.0)
        if offset_x:
            positions = pyflex.get_positions().reshape(-1, 4)
            positions[:, 0] += offset_x
            pyflex.set_positions(positions.flatten())
        return self.particles().copy()

    def particles(self):
        return pyflex.get_positions().reshape(-1, 4)[:, :3]

    def picker_positions(self):
        return pyflex.get_shape_states().reshape(-1, 14)[:2, :3]

    def add_rail(self):
        quarter_turn = np.sqrt(0.5)
        pyflex.add_capsule([self.settings["rail_radius"], self.settings["rail_half_length"]],
                           self.settings["rail_center"], [0, quarter_turn, 0, quarter_turn])
        pyflex.set_shape_states(pyflex.get_shape_states())

    def add_table(self):
        # Axis-aligned box; like the rail, added after the pickers so they stay the first shapes.
        center, half = list(self.settings["table_center"]), list(self.settings["table_half_extents"])
        radius = self.settings.get("table_edge_radius", 0.0)
        if radius:
            # Set the box back and put a rail-like capsule along its near top edge, flush
            # with the top, so the cloth meets a rounded lip instead of a sharp corner.
            lip = [center[0] - half[0] + radius, center[1] + half[1] - radius, center[2]]
            center[0] += radius / 2
            half[0] -= radius / 2
        pyflex.add_box(half, center, [0, 0, 0, 1])
        if radius:
            quarter_turn = np.sqrt(0.5)
            pyflex.add_capsule([radius, half[2]], lip, [0, quarter_turn, 0, quarter_turn])
        pyflex.set_shape_states(pyflex.get_shape_states())

    def prepare_corner_grasps(self):
        dimx, dimy = self.settings["cloth_size"]
        starts = self.particles()[[0, dimx * (dimy - 1)]].copy()
        ends = self.particles()[[dimx - 1, dimx * dimy - 1]].copy()
        starts[:, 1] += 0.02
        ends[:, 1] += 0.02
        self.action_tool.set_picker_pos(starts)
        return starts, ends

    def prepare_probe_grasps(self, kind):
        dimx, dimy = self.settings["cloth_size"]
        if kind == "lift":
            indices = [0, dimx * (dimy - 1)]
        elif kind == "pull":
            indices = [dimx * (dimy // 2), dimx * (dimy // 2) + dimx - 1]
        else:
            raise ValueError("Unknown probe.")
        starts = self._get_flat_pos()[indices].copy()
        starts[:, 1] = 0.025
        self.action_tool.set_picker_pos(starts)
        return starts, indices

    def cloth_image(self):
        image, depth = pyflex.render_cloth()
        camera = self.camera_params["default_camera"]
        return image.reshape(camera["height"], camera["width"], 4)[::-1, :, :3].copy()

    def step_targets(self, targets, grip):
        targets = np.asarray(targets, dtype=np.float64)
        if targets.shape != (2, 3) or not np.isfinite(targets).all():
            raise ValueError("Targets must be finite [2, 3] coordinates.")
        lower = self.action_tool.picker_low + self.action_tool.picker_radius
        upper = self.action_tool.picker_high - self.action_tool.picker_radius
        if np.any(targets < lower) or np.any(targets > upper):
            raise ValueError("Target outside picker workspace; refusing silent clipping.")
        delta = targets - self.picker_positions()
        if np.max(np.abs(delta)) > 0.010001:
            raise ValueError("Target exceeds the per-axis 0.01 displacement limit.")
        grips = np.broadcast_to(np.asarray(grip, dtype=np.float32), (2,))
        action = np.column_stack((delta, grips)).astype(np.float32).flatten()
        _, reward, done, info = self.step(action)
        return action, reward, info

    def quality_components(self, initial_positions):
        positions = self.particles()
        pair = np.linalg.norm(positions[self.fold_group_a] - positions[self.fold_group_b], axis=1).mean()
        stationary = np.linalg.norm(positions[self.fold_group_b] - initial_positions[self.fold_group_b], axis=1).mean()
        width = np.ptp(initial_positions[:, 0])
        return {"pair_error": float(pair), "stationary_error": float(stationary),
                "initial_width": float(width), "quality": float(-(pair + 1.2 * stationary) / width)}
