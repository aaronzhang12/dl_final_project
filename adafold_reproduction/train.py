"""Train the full networks on real simulated trajectories, with resumable checkpoints."""
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch

from network import Dynamics
from protocol import (BASE, DATA, PAPER, PAPER_N, MIXED_N, VALID_N, PAPER_EPOCHS,
                      MATCH_EPOCHS, MATERIALS, key, atomic_json)

class Corpus:
    def __init__(self, group):
        self.trajs, self.windows = [], []
        paths = sorted((DATA / group).glob("*.npz"))
        expected = {"paper": PAPER_N, "mixed": MIXED_N, "valid": VALID_N, "smoke": 2}[group]
        if len(paths) != expected:
            raise ValueError(f"{group}: expected {expected} trajectories, found {len(paths)}")
        for path in paths:
            with np.load(path) as f:
                mesh, grip = f["mesh"], f["grip"]
                mid = MATERIALS.index(tuple(f["material"]))
            idx = len(self.trajs)
            self.trajs.append((mesh, grip, mid))
            self.windows.extend((idx, t) for t in range(len(grip)-3))

    def batch(self, indices, augment):
        items = [(self.trajs[self.windows[i][0]], self.windows[i][1]) for i in indices]
        nodes = min(len(traj[0][0]) for traj, _ in items)
        pc, gr, ids = [], [], []
        for (mesh, grip, mid), t in items:
            ts = np.maximum(np.arange(t-3, t+4), 0)
            select = np.linspace(0, mesh.shape[1]-1, nodes, dtype=int)
            pc.append(mesh[ts[:, None], select])
            gr.append(grip[ts])
            ids.append(mid)
        p, g = [torch.as_tensor(np.stack(x), device="cuda") for x in (pc, gr)]
        if augment:
            from scipy.spatial.transform import Rotation
            n = len(items)
            angles = np.random.uniform(-10, 10, (n,3))
            matrix = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
            scales = np.ones((n,3))
            scales[:, :2] = np.random.uniform(0.8, 1.2, (n,2))
            transform = torch.as_tensor(scales[:, :, None]*matrix.transpose(0,2,1),
                                        dtype=p.dtype, device=p.device)
            shift = torch.rand(n,1,3, device=p.device)*2-1
            shift *= p.new_tensor([.05, .05, .01])
            p = p @ transform[:, None] + shift[:, :, None]
            g = g @ transform + shift
            p = p + torch.randn_like(p)*.001
        return p, g, ids

def probe_features():
    path = DATA / "dino-vits14.pt"
    if path.is_file():
        return torch.load(path, weights_only=True, map_location="cuda")
    import hashlib
    folder = Path.home() / "scratch/cloth-transfer/learning-v1"
    sys.path.insert(0, str(folder / "dinov2"))
    from dinov2.models.vision_transformer import vit_small
    backbone = vit_small(patch_size=14, img_size=518, init_values=1.0, block_chunks=0)
    weights = folder / "dinov2_vits14.pth"
    backbone.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    backbone.cuda().eval()
    feats = []
    with torch.no_grad():
        for pair in MATERIALS:
            with np.load(DATA / "clip" / (key(pair)+".npz")) as f:
                x = torch.from_numpy(f["frames"]).cuda().permute(0,3,1,2).float()/255
            x -= x.new_tensor([.485,.456,.406])[None,:,None,None]
            x /= x.new_tensor([.229,.224,.225])[None,:,None,None]
            feats.append(backbone.forward_features(x)["x_norm_clstoken"].cpu())
    feats = torch.stack(feats)
    assert feats.shape == (len(MATERIALS),12,384) and torch.isfinite(feats).all()
    # Concurrent jobs produce identical frozen features. Publish a whole file atomically.
    tmp = path.with_suffix(f".{os.getpid()}.partial")
    torch.save(feats, tmp)
    tmp.replace(path)
    atomic_json(DATA / "dino.json", {"weights_sha256":hashlib.sha256(weights.read_bytes()).hexdigest()})
    return feats.cuda()

def objective(model, p, g, ids, features):
    displacement = g[:,1:]-g[:,:-1]
    observed = torch.cat([displacement[:,:3], torch.zeros_like(g[:,:1])], dim=1)
    z = model.context(p[:,:4], g[:,:4], observed,
                      features[ids] if model.use_probe else None)
    state = p[:,3]
    losses = []
    for i in range(3):
        state = model.move(state, g[:,3+i], displacement[:,3+i], z)
        losses.append(torch.nn.functional.mse_loss(state, p[:,4+i]))
    return torch.stack(losses).mean()

def main(stage):
    assert torch.cuda.is_available()
    torch.set_num_threads(1)
    torch.manual_seed(1234)
    torch.set_float32_matmul_precision("high")
    if stage == "smoke":
        from collect import run
        (DATA / "smoke").mkdir(exist_ok=True)
        for i in range(2):
            run(("smoke", PAPER, i))
    data = Corpus({"paper":"paper","matched":"mixed","probe":"mixed","smoke":"smoke"}[stage])
    validation = data if stage == "smoke" else Corpus("valid")
    model = Dynamics(use_probe=(stage == "probe")).cuda()
    features = probe_features() if model.use_probe else None
    folder = BASE / "checkpoints" / stage
    folder.mkdir(parents=True, exist_ok=True)
    latest = folder/"latest.pt"
    start = 0
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001 if stage in ("paper","smoke") else 0.0001)
    if latest.is_file():
        state = torch.load(latest, weights_only=True)
        model.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        start = state["epoch"]
    elif stage in ("matched","probe"):
        source = torch.load(BASE/"checkpoints/paper/latest.pt", weights_only=True)
        assert source["epoch"] == PAPER_EPOCHS
        missing, extra = model.load_state_dict(source["weights"], strict=False)
        assert not extra and all(k.startswith(("video.","project.")) for k in missing)
    epochs = {"paper":PAPER_EPOCHS,"matched":MATCH_EPOCHS,"probe":MATCH_EPOCHS,"smoke":1}[stage]
    print(dict(stage=stage, start=start, epochs=epochs, windows=len(data.windows),
               device=torch.cuda.get_device_name(), parameters=sum(p.numel() for p in model.parameters())), flush=True)
    count = int(os.environ.get("AF_SLICES","1"))
    end = min(epochs, start + int(np.ceil(epochs/count)))
    for epoch in range(start, end):
        clock = time.monotonic()
        np.random.seed(1234+epoch)
        torch.manual_seed(1234+epoch)
        order = np.random.permutation(len(data.windows))
        model.train()
        total = 0.
        for begin in range(0, len(order), 32):
            ids = order[begin:begin+32]
            optimizer.zero_grad(set_to_none=True)
            for micro in range(0,len(ids),8):
                subset = ids[micro:micro+8]
                loss = objective(model, *data.batch(subset, True), features)
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite dynamics loss")
                (loss * (len(subset)/len(ids))).backward()
                total += loss.detach().item()*len(subset)
            optimizer.step()
            if epoch == start and begin in (0, 32, 288):
                torch.cuda.synchronize()
                print(dict(train_windows=begin+len(ids), elapsed=time.monotonic()-clock),flush=True)
        model.eval()
        val_ids = np.linspace(0,len(validation.windows)-1,min(128,len(validation.windows)),dtype=int)
        with torch.no_grad():
            vloss = sum(objective(model,*validation.batch(v,False),features).item()*len(v)
                        for v in np.array_split(val_ids, int(np.ceil(len(val_ids)/8)))) / len(val_ids)
        row = dict(epoch=epoch+1, train_mse=total/len(order), val_mse=vloss, seconds=time.monotonic()-clock)
        temp = latest.with_suffix(".partial")
        torch.save(dict(epoch=epoch+1, weights=model.state_dict(), optimizer=optimizer.state_dict()),temp)
        temp.replace(latest)
        atomic_json(folder/f"epoch-{epoch+1:04}.json",row)
        print(row, flush=True)

if __name__ == "__main__":
    main(sys.argv[1])
