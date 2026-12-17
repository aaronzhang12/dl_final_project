"""Closed-loop MPPI with the paper's horizon, candidate budget and footprint cost."""
from collections import deque
import hashlib
import json
import os
import sys
import time
import numpy as np
import torch

from collect import pilot
from Adafold.trajectory.trajectory import Action_Sampler_Simple
from network import Dynamics
from protocol import (BASE, MATERIALS, TEST, HISTORICAL, PAPER_EPOCHS, MATCH_EPOCHS,
                      key, atomic_json)
from train import probe_features

def unique_count(values):
    values = values.sort(dim=-1).values
    return 1 + (values[:,1:] != values[:,:-1]).sum(-1)

def iou(pred, target):
    # Same grid origin and occupancy convention as the scored physical fold.
    target = target[None,:,:2].expand(len(pred), -1, -1)
    pred = pred[:,:,:2]
    origin = torch.minimum(pred.amin(1), target.amin(1))[:,None]
    top, bottom = [((p - origin)/.01).floor().long() for p in (pred,target)]
    stride = torch.maximum(top[:,:,1].amax(1), bottom[:,:,1].amax(1))[:,None]+1
    a,b = [p[:,:,0]*stride + p[:,:,1] for p in (top,bottom)]
    union = unique_count(torch.cat([a,b],dim=-1))
    return (unique_count(a) + unique_count(b) - union) / union

@torch.inference_mode()
def plan(model, mesh, grip, z, target, trajectories, initial):
    # Score all 100 candidates from this real observation. Chunk only the GPU work.
    scores = []
    for paths in np.array_split(trajectories, 5):
        a = torch.as_tensor(paths[:,:12], dtype=torch.float32, device="cuda")
        p = mesh.expand(len(a),-1,-1)
        g = grip.expand(len(a),-1)
        score = torch.zeros(len(a),device="cuda")
        xy = (g+a[:,0])[:,:2]
        outside = ((xy < initial[0]) | (xy > initial[1])).any(1)
        for h in range(a.shape[1]):
            p = model.move(p,g,a[:,h],z.expand(len(a),-1))
            g = g + a[:,h]
            score = score + (.5 ** (a.shape[1]-1-h)) * iou(p,target)
        scores.append((score-.03*outside.float()).cpu().numpy())
    scores = np.concatenate(scores)
    weights = np.exp((scores-scores.max())/.01)
    weights /= weights.sum()
    return np.einsum("b,btd->td",weights,trajectories)

def t32(arr):
    return torch.as_tensor(np.asarray(arr),device="cuda",dtype=torch.float32)

def execute(model, scene, seed, features):
    np.random.seed(seed)
    torch.manual_seed(seed)
    start, place = scene.initial[[0,24]].copy()
    scene.grasp(0)
    scene.go(start + [0,0,.01])
    path = [scene.position.copy()]
    place[2] = .01
    history = deque([scene.mesh()[scene.moving]]*4,maxlen=4)
    grips = deque([scene.position.copy()]*4,maxlen=4)
    actions = deque([np.zeros(3)]*3,maxlen=3)
    means = np.zeros((12,3))
    render = [scene.rgb()]
    target = t32(scene.target)
    initial = t32([scene.initial[:,:2].min(0),scene.initial[:,:2].max(0)])
    pp_dir = place-scene.position
    for step in range(32):
        if np.linalg.norm(scene.position-place)<.03:
            break
        if len(means):
            sampler = Action_Sampler_Simple(N=len(means), action_len=.03, noise_sigma=.01,
                         pp_dir=pp_dir, place=place, starting_point=scene.position, sampling_mean=means)
            paths = sampler.generate_dataset(num_trajectories=100, starting_point=scene.position,
                                             target_point=place, prob=False)
            candidates = np.diff(np.asarray(paths),axis=1)
            if not np.isfinite(candidates).all():
                raise ValueError("Non-finite candidate trajectory")
            with torch.inference_mode():
                z = model.context(t32(history)[None], t32(grips)[None],
                                  t32([*actions,np.zeros(3)])[None],features)
                updated = plan(model,t32(history[-1])[None],t32(grips[-1])[None],z,
                               target,candidates,initial)[:len(means)]
            lengths = np.linalg.norm(updated,axis=1,keepdims=True)
            updated = np.divide(.03*updated,lengths,out=np.zeros_like(updated),where=lengths>1e-10)
            action, means = updated[0], updated[1:]
        else:
            difference = place - scene.position
            action = difference * min(1., .03/np.linalg.norm(difference))
        prev = scene.position.copy()
        scene.go(prev+action)
        actions.append(scene.position-prev)
        history.append(scene.mesh()[scene.moving])
        grips.append(scene.position.copy())
        path.append(scene.position.copy())
    render.append(scene.rgb())
    scene.release()
    render.append(scene.rgb())
    return pilot.overlap(scene), path, render

def saved_model(stage):
    chk = torch.load(BASE/"checkpoints"/stage/"latest.pt",weights_only=True)
    assert chk["epoch"] == (PAPER_EPOCHS if stage=="paper" else MATCH_EPOCHS)
    model = Dynamics(use_probe=stage=="probe").cuda().eval()
    model.load_state_dict(chk["weights"])
    return model

def main(stage):
    from PIL import Image
    is_paper = stage=="eval-paper"
    models = {"paper": saved_model("paper")} if is_paper else {
        "matched":saved_model("matched"), "probe":saved_model("probe")}
    features = None if is_paper else probe_features()
    folder = BASE/"results"/stage
    folder.mkdir(parents=True,exist_ok=True)
    pilot.pb.connect(pilot.pb.DIRECT)
    begun = time.monotonic()
    shard = int(os.getenv("SLURM_ARRAY_TASK_ID", "0"))
    shards = int(os.getenv("AF_SHARDS", "1"))
    for cohort, cloths, repeats in (("fresh",TEST,20),("historical",HISTORICAL,3)):
        for rep in range(repeats):
            for i, cloth in enumerate(cloths):
                if (rep * len(cloths) + i) % shards != shard:
                    continue
                swap = cloths[(i+1+rep%(len(cloths)-1))%len(cloths)]
                seed = 73000+rep*100+i
                arms = ["triangle","shared","paper"] if is_paper else ["matched","correct","swapped"]
                for arm in arms:
                    if arm in ("triangle","shared") and rep:
                        continue  # These fixed paths and physical resets are deterministic.
                    name = f"{cohort}-{key(cloth)}-r{rep:02d}-{arm}"
                    record = folder/(name+".json")
                    if record.is_file():
                        continue
                    scene = pilot.Scene(*cloth)
                    initial_hash = hashlib.sha256(scene.initial.tobytes()).hexdigest()
                    if arm in ("triangle","shared"):
                        calibrated = BASE/"results/fixed"/(name+".json")
                        if calibrated.is_file():
                            prior = json.loads(calibrated.read_text())
                            if prior["initial_sha256"] == initial_hash:
                                atomic_json(record,dict(prior,physical_source="fixed CPU allocation"))
                                continue
                        score,*_ = pilot.fold(scene, .08 if arm=="triangle" else .04,
                                              .0 if arm=="triangle" else .06,arm=="shared")
                        path, frames = [],[scene.rgb()]
                    else:
                        use_video = arm in ("correct","swapped")
                        owner = cloth if arm=="correct" else swap
                        rgb = features[MATERIALS.index(owner)][None] if use_video else None
                        score,path,frames = execute(models["probe" if use_video else arm],scene,seed,rgb)
                    if rep==0 and i==0:
                        Image.fromarray(np.concatenate(frames,axis=1)).save(folder/(name+".png"))
                    atomic_json(record,dict(cohort=cohort,cloth=cloth,rep=rep,seed=seed,arm=arm,
                                probe_owner=(cloth if arm=="correct" else swap if arm=="swapped" else None),
                                iou=float(score),initial_sha256=initial_hash,path=np.asarray(path).tolist()))
        print(cohort, "complete",time.monotonic()-begun,flush=True)

if __name__=="__main__":
    main(sys.argv[1])
