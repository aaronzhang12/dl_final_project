from dataclasses import dataclass
import json

import numpy as np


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


class RailRuns:
    def __init__(self, output):
        self.paths = {}
        self.outcomes = {}
        for path in sorted(output.glob("wsl-drape-*/manifest.json")):
            manifest = json.loads(path.read_text())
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
                self.outcomes[key] = measure_drape(mesh["final"], settings)
        return self.outcomes[key]
