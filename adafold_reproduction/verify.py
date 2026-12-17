"""GPU checks using development cloths only; includes one end-to-end planned fold."""
import time
import numpy as np
import torch
from PIL import Image
from collect import pilot
from evaluate import execute, iou
from network import Dynamics
from protocol import BASE, PAPER, atomic_json
from train import Corpus, objective, probe_features

def main():
    torch.manual_seed(1234)
    model = Dynamics().cuda().eval()
    model.load_state_dict(torch.load(BASE/"checkpoints/smoke/latest.pt",weights_only=True)["weights"])
    corpus = Corpus("smoke")
    augmented = Dynamics(True).cuda()
    augmented.load_state_dict(model.state_dict(),strict=False)
    features = probe_features()
    # Same actual inputs and FPS randomness must give an identical answer with
    # the initially zero projection. Gradients must reach the probe projection.
    batch = corpus.batch([0,1],False)
    torch.manual_seed(1234)
    a = objective(model,*batch,None)
    torch.manual_seed(1234)
    b = objective(augmented,*batch,features)
    torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-8)
    b.backward()
    assert augmented.project.weight.grad.abs().sum().item()>0
    pilot.pb.connect(pilot.pb.DIRECT)
    scene = pilot.Scene(*PAPER)
    p = torch.tensor(scene.mesh()[scene.moving],device="cuda",dtype=torch.float64)[None]
    q = torch.tensor(scene.target,device="cuda",dtype=torch.float64)
    assert abs(iou(p,q).item()-pilot.overlap(scene))<1e-6
    clock = time.monotonic()
    score, path, frames = execute(model,scene,90210,None)
    folder = BASE/"results/verify"
    folder.mkdir(parents=True,exist_ok=True)
    Image.fromarray(np.concatenate(frames,axis=1)).save(folder/"development.png")
    row = dict(development_only=True, scene=PAPER, iou=score, seconds=time.monotonic()-clock,
               moves=len(path)-1, source_windows=len(corpus.windows),device=torch.cuda.get_device_name())
    atomic_json(folder/"verified.json",row)
    print(row)

if __name__=="__main__":
    main()
