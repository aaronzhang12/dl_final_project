"""Make a visual explanation from one actual probe and one actual folding trajectory."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle
import numpy as np

root = Path(__file__).resolve().parent / "results"
data = np.load(root / "e20_b20.npz")
fig, axes = plt.subplots(2, 3, figsize=(9, 5.5))
fig.subplots_adjust(left=.06, right=.99, top=.84, bottom=.09, hspace=.68, wspace=.06)
fig.text(.06, .955, "Before the fold", fontsize=16, weight="bold")
fig.text(.06, .910, "One RGB camera watches an edge lift vertically and return.", fontsize=11)
for ax, frame, title in zip(axes[0], (0, 5, 11), ("Grasp the edge", "Lift 6 cm", "Lower in place")):
    ax.imshow(data["frames"][frame, 58:178, 10:199])
    ax.set_title(title, fontsize=10)
    ax.axis("off")

fig.text(.06, .485, "After a fresh reset", fontsize=16, weight="bold")
fig.text(.06, .44, "Actual simulated fold, viewed from above. The outline marks the target half.", fontsize=11)
initial = data["initial"]
mesh = data["mesh_3"]
gripper = data["gripper_3"]
grid = np.arange(625).reshape(25, 25)
quads = np.stack([grid[:-1,:-1], grid[:-1,1:], grid[1:,1:], grid[1:,:-1]], -1).reshape(-1, 4)
moving = initial[quads, 1].mean(1) > 0
for ax, t, title in zip(axes[1], (0, len(mesh)//2, len(mesh)-1),
                        ("After the common opening", "Crossing the sheet", "At placement, before release")):
    corners = mesh[t][quads]
    order = np.argsort(corners[:, :, 2].mean(1))
    colors = np.where(moving[order], "#3189bb", "#cad4d9")
    ax.add_collection(PolyCollection(corners[order, :, :2], facecolors=colors, edgecolors=colors, linewidths=.35))
    ax.add_patch(Rectangle((-.10, -.10), .20, .10, fill=False, edgecolor="#283943",
                           linestyle="--", linewidth=1.1))
    ax.scatter(*gripper[t,:2], s=48, color="#d55e00", edgecolor="white", linewidth=.8, zorder=5)
    ax.set(xlim=(-.125,.125), ylim=(-.119,.119), aspect="equal")
    ax.set_title(title, fontsize=10, pad=2)
    ax.axis("off")
fig.text(.06, .025, "Blue shows the moving half. The orange dot marks the gripper.", fontsize=9)
fig.savefig(root / "episode.png", dpi=160, facecolor="white")
