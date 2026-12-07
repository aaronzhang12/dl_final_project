from dataclasses import dataclass
import json

import numpy as np

from cloth_transfer.sim.demo_config import table_edge


@dataclass(frozen=True)
class Drape:
    far_share: float
    on_rail: bool

    def error(self, reference):
        return abs(self.far_share - reference.far_share)

    def cost(self, reference):
        return self.error(reference) + float(not self.on_rail)


def measure_drape(particles, settings):
    x, y, z = (particles - np.asarray(settings["rail_center"])).T
    inside = abs(z) <= settings["rail_half_length"]
    crown = (y >= 0) & (np.hypot(x, y) <= settings["rail_radius"] + 0.0125)
    below = inside & (y < 0)
    regions = (inside & crown, below & (x < 0), below & (x > 0))
    on_rail = all(region.mean() >= 0.01 for region in regions)
    return Drape(float((x > 0).mean()), on_rail)


def measure_table_drape(particles, settings):
    """Share of the cloth resting on the table top; `on_rail` means it stayed on the table."""
    edge_x, top = table_edge(settings)
    x = particles[:, 0] - edge_x
    y = particles[:, 1] - top
    z = particles[:, 2] - settings["table_center"][2]
    depth, half_width = 2 * settings["table_half_extents"][0], settings["table_half_extents"][2]
    resting = (x >= 0) & (x <= depth) & (abs(z) <= half_width) & (y >= -0.005)
    return Drape(float(resting.mean()), bool(resting.mean() >= 0.01))


# Simulator mode -> outcome measure. A design.json picks one with "mode" (default "drape").
MEASURES = {"drape": measure_drape, "edge": measure_table_drape}


class RailRuns:
    def __init__(self, output, mode="drape"):
        self.paths = {}
        self.outcomes = {}
        self.measure = MEASURES[mode]
        for path in sorted(output.glob("*/manifest.json")):
            manifest = json.loads(path.read_text())
            if manifest.get("mode") != mode:
                continue
            if not (manifest["valid"] and manifest.get("released") and manifest["status"] == "completed"):
                continue
            settings = manifest["settings"]
            key = (settings["bend_stiffness"], settings["start_offset_x"], settings["release_offset_x"])
            if key in self.paths:
                raise ValueError(f"Duplicate execution for {key}")
            self.paths[key] = path.parent

    def outcome(self, key):
        if key not in self.outcomes:
            folder = self.paths[key]
            settings = json.loads((folder / "manifest.json").read_text())["settings"]
            with np.load(folder / "geometry.npz") as mesh:
                self.outcomes[key] = self.measure(mesh["final"], settings)
        return self.outcomes[key]
