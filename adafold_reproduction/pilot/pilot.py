"""Physical feasibility screen for one extra observation before AdaFold's half-fold.

Run from this directory with NumPy, Pillow, PyBullet (authors' fork) and the
authors' checkout in upstream/. Each process owns one DIRECT physics client.
"""
import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pybullet as pb
from PIL import Image


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "upstream/assistive_gym/envs/assets"
OUT = ROOT / "results"
LEVELS = (20, 60, 100)
ACTIONS = tuple(itertools.product((0.04, 0.08, 0.12), (0.0, 0.06)))
HOME = [0.2, 0.2, 0.2]
IDENTITY = [0, 0, 0, 1]


class Scene:
    """Small headless adapter following half_folding_former.py and mpc_planner.py."""

    def __init__(self, elastic, bend):
        pb.resetSimulation(pb.RESET_USE_DEFORMABLE_WORLD)
        pb.setTimeStep(0.01)
        pb.setGravity(0, 0, -9.81)
        pb.loadURDF(str(ASSETS / "plane/plane.urdf"))
        self.cloth = pb.loadSoftBody(
            str(ASSETS / "clothing/bl_cloth_25_cuts.obj"), scale=0.1, mass=0.5,
            useBendingSprings=1, useMassSpring=1, springElasticStiffness=elastic,
            springDampingStiffness=1.5, springDampingAllDirections=0,
            springBendingStiffness=bend, useNeoHookean=0, useSelfCollision=1,
            collisionMargin=0.0001, frictionCoeff=1.5, useFaceContact=1,
        )
        pb.changeVisualShape(self.cloth, -1, rgbaColor=[0.25, 0.64, 0.92, 1],
                             flags=pb.VISUAL_SHAPE_DOUBLE_SIDED)
        pb.setPhysicsEngineParameter(numSubSteps=16)
        rotation = pb.getQuaternionFromEuler([np.pi / 2, 0, -np.pi / 2])
        pb.resetBasePositionAndOrientation(self.cloth, [0, 0, 0], rotation)
        pb.resetBasePositionAndOrientation(self.cloth, [0, 0, 0.1], rotation)
        collision = pb.createCollisionShape(pb.GEOM_SPHERE, radius=0.01)
        visual = pb.createVisualShape(pb.GEOM_SPHERE, radius=0.01, rgbaColor=[0.9, 0.3, 0.1, 1])
        self.gripper = pb.createMultiBody(0, collision, visual, HOME)
        self.wait(30)
        self.initial = self.mesh()
        assert self.initial.shape == (625, 3) and np.isfinite(self.initial).all()
        self.moving = self.initial[:, 1] > 0
        self.target = self.initial[~self.moving]

    @staticmethod
    def wait(steps):
        for _ in range(steps):
            pb.stepSimulation()

    def mesh(self):
        return np.array(pb.getMeshData(self.cloth, flags=pb.MESH_DATA_SIMULATION_MESH)[1])

    def grasp(self, vertex):
        self.position = self.mesh()[vertex].copy()
        pb.resetBasePositionAndOrientation(self.gripper, self.position, IDENTITY)
        self.anchor = pb.createSoftBodyAnchor(self.cloth, vertex, self.gripper, -1, [0, 0, 0])

    def go(self, goal):
        goal = np.array(goal, dtype=float)
        goal[2] = np.clip(goal[2], 0.01, 2)
        # Released planner's hz=100 and frame_skip=4 give two increments of four steps.
        increment = (goal - self.position) / 2
        for _ in range(2):
            self.position += increment
            pb.resetBasePositionAndOrientation(self.gripper, self.position, IDENTITY)
            self.wait(4)

    def release(self):
        pb.removeConstraint(self.anchor)
        pb.resetBasePositionAndOrientation(self.gripper, HOME, IDENTITY)
        self.position = np.array(HOME, dtype=float)
        self.wait(20)
        self.go(HOME)  # The planner collects one final zero action after place().

    def rgb(self):
        view = pb.computeViewMatrix([-0.30, 0.31, 0.20], [0, 0, 0.032], [0, 0, 1])
        proj = pb.computeProjectionMatrixFOV(41, 1, 0.01, 3)
        image = pb.getCameraImage(224, 224, view, proj, renderer=pb.ER_TINY_RENDERER,
                                  shadow=0, lightDirection=[-0.6, 0.3, 1])
        return np.asarray(image[2], dtype=np.uint8).reshape(224, 224, 4)[:, :, :3].copy()


def probe(scene):
    # Midpoint of the near edge, spatially separate from the fold's corner grasp.
    near_y = scene.initial[:, 1].max()
    vertex = np.argmin(np.linalg.norm(scene.initial[:, :2] - [0.0, near_y], axis=1))
    scene.grasp(vertex)
    flat = scene.position.copy()
    heights = [0, 0.012, 0.024, 0.036, 0.048, 0.060, 0.060, 0.048, 0.036, 0.024, 0.012, 0]
    frames = []
    for index, height in enumerate(heights):
        if index:
            scene.go(flat + [0, 0, height])
        frames.append(scene.rgb())
    return np.stack(frames)


def follow(scene, points):
    # Same segment interpolation count as Trajectory.interpol_waypoints (rw=True).
    meshes, poses = [scene.mesh()], [scene.position.copy()]
    for start, end in zip(points[:-1], points[1:]):
        count = max(1, int(np.linalg.norm(end - start) / 0.03))
        for i in range(1, count + 1):
            scene.go(start + (end - start) * i / count)
            meshes.append(scene.mesh())
            poses.append(scene.position.copy())
    return np.stack(meshes), np.stack(poses)


def overlap(scene):
    # Same 1 cm point occupancy, pair-specific grid origin and initial reference
    # as upstream's compute_iou. Sets avoid an out-of-bounds max-edge bin.
    top = scene.mesh()[scene.moving, :2]
    target = scene.target[:, :2]
    origin = np.minimum(top.min(0), target.min(0))
    grids = [set(map(tuple, np.floor((xy - origin) / 0.01).astype(int))) for xy in (top, target)]
    return len(grids[0] & grids[1]) / len(grids[0] | grids[1])


def fold(scene, height, inward, shared_opening=True):
    pick, place = scene.initial[[0, 24]].copy()
    scene.grasp(0)
    scene.go(pick + [0, 0, 0.01])  # Upstream's post-grasp offset.
    history = [scene.mesh()]
    if shared_opening:
        direction = place - pick
        direction[2] = 0
        scene.go(scene.position + 0.012 * direction / np.linalg.norm(direction) + [0, 0, 0.018])
        history.append(scene.mesh())
    start = scene.position.copy()
    apex = (start + place) / 2
    apex[0] += inward
    apex[2] = height
    meshes, poses = follow(scene, (start, apex, place))
    scene.release()
    return overlap(scene), np.stack(history), meshes, poses


def collect(setting):
    elastic, bend = setting
    client = pb.connect(pb.DIRECT)
    try:
        clip = probe(Scene(elastic, bend))
        clip_repeat = probe(Scene(elastic, bend))
        scene = Scene(elastic, bend)
        initial = scene.initial.copy()
        triangular_iou, _, _, _ = fold(scene, 0.08, 0.0, shared_opening=False)
        scores = []
        paths = {}
        for action_id, (height, inward) in enumerate(ACTIONS):
            scene = Scene(elastic, bend)
            score, history, meshes, poses = fold(scene, height, inward)
            scores.append(score)
            paths[f"mesh_{action_id}"] = meshes.astype(np.float32)
            paths[f"gripper_{action_id}"] = poses.astype(np.float32)
        np.savez_compressed(OUT / f"e{elastic}_b{bend}.npz", frames=clip, initial=initial,
                            repeat_max_pixel_diff=np.abs(clip.astype(int) - clip_repeat).max(),
                            history=history, scores=scores, triangular=triangular_iou, **paths)
        if setting in ((20, 20), (100, 100)):
            montage = Image.fromarray(np.concatenate([clip[i] for i in (0, 3, 5, 9, 11)], axis=1))
            montage.save(OUT / f"probe_{elastic}_{bend}.png")
        return setting, triangular_iou, np.round(scores, 3).tolist()
    finally:
        pb.disconnect(client)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    settings = [(20, 20)] if args.smoke else list(itertools.product(LEVELS, repeat=2))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(collect, settings):
            print(row, flush=True)
