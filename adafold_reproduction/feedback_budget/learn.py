"""Fit terminal scorers, two-stage Q functions and a simulator-trained policy."""
import json
import multiprocessing as mp
import os
import socket
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from sim import OUT, physical
from protocol import DATA, MATERIALS, SOURCE, VALID, atomic_json

def head(inputs,outputs):
    return nn.Sequential(nn.Linear(inputs,32),nn.Tanh(),nn.Linear(32,outputs))

def floats(x):
    return torch.as_tensor(np.asarray(x),dtype=torch.float32)

def onehot(a):
    return F.one_hot(a,num_classes=3).float()

class Policy(nn.Module):
    def __init__(self,method,video=True,feedback=True):
        super().__init__()
        self.method,self.use_video,self.feedback=method,video,feedback
        self.gru=nn.GRU(384,8,batch_first=True)
        self.first=head(20,9 if method=="scorer" else 4 if method=="actor" else 3)
        if method!="scorer":
            self.last=head(35,4 if method=="actor" else 3)

    def encode(self,video):
        if not self.use_video:
            return video.new_zeros(len(video),8)
        return self.gru(video)[1][0]

    def initial(self,z,x):
        return self.first(torch.cat((z,x*20),dim=1))

    def finish(self,z,x,y,a):
        observed=y*20 if self.feedback else torch.zeros_like(y)
        return self.last(torch.cat((z,x*20,observed,onehot(a)),dim=1))

class Trials:
    def __init__(self,evaluation_materials=None,extra_files=()):
        self.evaluation_materials=VALID if evaluation_materials is None else evaluation_materials
        rows=[json.loads(p.read_text()) for p in sorted((OUT/"bank").glob("*.json"))]
        self.index={(tuple(r["cloth"]),r["first"],r["last"]):r for r in rows}
        assert len(rows)==len(self.index)==180
        extra=[json.loads(p.read_text()) for p in extra_files]
        self.index.update({(tuple(r["cloth"]),r["first"],r["last"]):r for r in extra})
        assert len(self.index)==len(rows)+len(extra)
        self.pairs=[*SOURCE,*self.evaluation_materials]
        features=torch.load(DATA/"dino-vits14.pt",weights_only=True,map_location="cpu")
        self.v=F.layer_norm(features[[MATERIALS.index(p) for p in self.pairs]],(384,))
        self.x=floats([self.index[p,0,0]["start"] for p in self.pairs])
        self.y=floats([[self.index[p,a,0]["mid"] for a in range(3)] for p in self.pairs])
        self.rewards=floats([[[self.index[p,a,b]["iou"] for b in range(3)]
                             for a in range(3)] for p in self.pairs])

    @torch.no_grad()
    def evaluate(self,model):
        rows=[]
        for k,p in enumerate(self.evaluation_materials,len(SOURCE)):
            t=time.perf_counter()
            z=model.encode(self.v[k:k+1]);x=self.x[k:k+1]
            v=model.initial(z,x)[0]
            if model.method=="scorer":
                a,b=divmod(int(v.argmax()),3)
            else:
                a=int(v[:3].argmax())
                b=int(model.finish(z,x,self.y[k:k+1,a],torch.tensor([a]))[0,:3].argmax())
            ms=(time.perf_counter()-t)*1000
            rows.append(dict(cloth=p,first=a,last=b,iou=self.index[p,a,b]["iou"],ms=ms))
        return rows

def fit(data,method,video,feedback,seed):
    torch.manual_seed(seed)
    net=Policy(method,video,feedback)
    opt=torch.optim.Adam(net.parameters(),lr=.002)
    n=len(SOURCE)
    v,x,y,r=data.v[:n],data.x[:n],data.y[:n],data.rewards[:n]
    actions=torch.arange(3).repeat(n)
    def terminals(z):
        return net.finish(z.repeat_interleave(3,0),x.repeat_interleave(3,0),y.reshape(-1,12),actions).reshape(n,3,3)
    for epoch in range(160):
        z=net.encode(v)
        pred=net.initial(z,x).reshape(n,3,3) if method=="scorer" else terminals(z)
        loss=F.mse_loss(pred,r)
        opt.zero_grad();loss.backward();opt.step()
    if method=="q":
        with torch.no_grad():
            z=net.encode(v)
            target=terminals(z).max(-1).values
        opt=torch.optim.Adam(net.first.parameters(),lr=.002)
        for epoch in range(120):
            loss=F.mse_loss(net.initial(z,x),target)
            opt.zero_grad();loss.backward();opt.step()
    return net.eval()

def head_arrays(module):
    return [p.detach().numpy().copy() for p in module.parameters()]

def online_episode(args):
    pair,z,w0,w1,seed=args
    rng=np.random.default_rng(seed)
    def choice(w,inputs):
        w0,b0,w1,b1=w
        v=(w1 @ np.tanh(w0 @ inputs+b0)+b1)[:3]
        pr=np.exp(v-v.max())
        return int(rng.choice(3,p=pr/pr.sum()))
    def first(x):
        return choice(w0,np.concatenate((z,np.asarray(x)*20)).astype('float32'))
    def last(x,y,a):
        return choice(w1,np.concatenate((z,np.asarray(x)*20,np.asarray(y)*20,np.eye(3)[a])).astype('float32'))
    return physical(pair,first,last)

def replay_validation(spec):
    return physical(*spec)

def online(data):
    torch.manual_seed(2470)
    net=Policy("actor")
    for h in (net.first,net.last):
        nn.init.zeros_(h[-1].weight);nn.init.zeros_(h[-1].bias)
    opt=torch.optim.Adam(net.parameters(),lr=.008)
    curve={0:data.evaluate(net)}
    trace=[]
    begin=time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(16,int(os.environ["SLURM_CPUS_PER_TASK"])),mp_context=mp.get_context("spawn")) as pool:
        specs=[(pair,a,b) for pair in VALID for a in range(3) for b in range(3)]
        checks=list(pool.map(replay_validation,specs))
        validation_replay=[]
        for row in checks:
            ref=data.index[tuple(row["cloth"]),row["first"],row["last"]]
            validation_replay.append(dict(cloth=row["cloth"],first=row["first"],last=row["last"],
                                        bank_iou=ref["iou"],live_iou=row["iou"],
                                        same_initial=row["initial"]==ref["initial"]))
        atomic_json(OUT/"validation-replay.json",dict(host=socket.gethostname(),rows=validation_replay))
        online_begin=time.perf_counter()
        for batch in range(8):
            video=data.v[:len(SOURCE)]
            z=net.encode(video)
            w0,w1=head_arrays(net.first),head_arrays(net.last)
            jobs=[(p,z[i].detach().numpy(),w0,w1,730100+batch*16+i) for i,p in enumerate(SOURCE)]
            rows=list(pool.map(online_episode,jobs))
            for r in rows:
                p=tuple(r["cloth"])
                observed=data.index[p,r["first"],r["last"]]
                r["bank_iou"]=observed["iou"]
                r["same_initial"]=r["initial"]==observed["initial"]
                if not np.isfinite(r["iou"]) or not 0<=r["iou"]<=1:
                    raise ValueError(f"Invalid live reward for {p}")
            x=floats([r["start"] for r in rows]);y=floats([r["mid"] for r in rows])
            a,b=[torch.tensor([r[k] for r in rows]) for k in ("first","last")]
            reward=floats([r["iou"] for r in rows])
            out0,out1=net.initial(z,x),net.finish(z,x,y,a)
            loss=0
            for q,chosen in ((out0,a),(out1,b)):
                dist=torch.distributions.Categorical(logits=q[:,:3])
                adv=reward-q[:,3]
                loss+=-(dist.log_prob(chosen)*adv.detach()).mean()+.5*adv.square().mean()-.01*dist.entropy().mean()
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
            trace.extend(rows)
            n=len(trace)
            atomic_json(OUT/"online-rollouts.json",trace)
            if n in (32,64,128):curve[n]=data.evaluate(net)
            print("online folds",n,"mean training IoU",reward.mean().item(),flush=True)
    torch.save(net.state_dict(),OUT/"actor.pt")
    return dict(curve=curve,host=socket.gethostname(),allocation_wall_seconds=time.perf_counter()-begin,wall_seconds=time.perf_counter()-online_begin,simulator_seconds=sum(r["seconds"] for r in trace))

def main():
    torch.set_num_threads(1)
    data=Trials()
    stats=dict(bank=json.loads((OUT/"bank.json").read_text()),fixed={},offline={})
    n=len(SOURCE)
    a,b=divmod(int(data.rewards[:n].mean(0).argmax()),3)
    for label,action in (("shared",(0,0)),("source_best",(a,b)),("oracle",None)):
        rows=[]
        for k,p in enumerate(VALID,n):
            a,b=action if action else divmod(int(data.rewards[k].argmax()),3)
            rows.append(dict(cloth=p,first=a,last=b,iou=data.index[p,a,b]["iou"]))
        stats["fixed"][label]=rows
    for method,video,feedback in (("scorer",False,False),("scorer",True,False),
                                   ("q",True,False),("q",True,True),("q",False,True)):
        label=f"{method}-video{int(video)}-apex{int(feedback)}"
        stats["offline"][label]=[]
        for seed in (2470,2471,2472):
            begin=time.perf_counter()
            fitted=fit(data,method,video,feedback,seed)
            fitting=time.perf_counter()-begin
            stats["offline"][label].append(dict(seed=seed,training_seconds=fitting,rows=data.evaluate(fitted)))
        print(label,flush=True)
    atomic_json(OUT/"offline.json",stats)
    stats["online"]=online(data)
    atomic_json(OUT/"pilot.json",stats)
    print("complete",flush=True)

if __name__=="__main__":
    main()
