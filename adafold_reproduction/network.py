"""The released PointNet++ history and forward modules with optional RGB conditioning."""
from types import SimpleNamespace
import torch
from torch import nn
import torch_geometric.nn as pyg

# Modern PyG calls the original PointConv operator PointNetConv.
if not hasattr(pyg, "PointConv"):
    pyg.PointConv = pyg.PointNetConv
from Adafold.args.arguments import get_argparse
from Adafold.model.base_models import PointNet2Cls, PointNet2Seg

def graph(points, grip, action, context=None):
    batch, nodes, _ = points.shape
    features = [points, torch.cat((grip, action), -1)[:, None].expand(-1, nodes, -1)]
    if context is not None:
        features.append(context[:, None].expand(-1, nodes, -1))
    return SimpleNamespace(x=torch.cat(features, -1).flatten(0, 1), pos=points.flatten(0, 1),
                           batch=torch.arange(batch, device=points.device).repeat_interleave(nodes))

class Dynamics(nn.Module):
    def __init__(self, use_probe=False):
        super().__init__()
        args = get_argparse(notebook=True)
        self.history = PointNet2Cls(args)
        self.forward_net = PointNet2Seg(args)
        self.use_probe = use_probe
        if use_probe:
            self.video = nn.GRU(384, 8, batch_first=True)
            self.project = nn.Linear(8, 32, bias=False)
            nn.init.zeros_(self.project.weight)

    def context(self, p, g, a, features=None):
        z = self.history(graph(p.flatten(0, 1), g.flatten(0, 1), a.flatten(0, 1)))
        if self.use_probe:
            z = z + self.project(self.video(features)[1][0])
        return z

    def move(self, p, g, a, z):
        # Equivalent to the released per-graph context copy, with a single broadcast.
        return self.forward_net(graph(p, g, a, z), encoding=None).reshape_as(p)
