"""Physically execute two-part, endpoint-preserving folds for the development pilot."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import multiprocessing as mp
import os
import time

import numpy as np
from PIL import Image
from collect import pilot
from protocol import BASE, SOURCE, VALID, key, atomic_json

OUT = BASE / "feedback-budget-v1"
# The first pair is the strongest previously selected shared motion.
APEX = ((.04,.06), (.08,.06), (.08,0.))
BEND = (0., -.03, .03)

def observe(scene):
    points = scene.mesh()[scene.moving]
    centre = scene.initial[scene.moving].mean(0)
    return np.concatenate([points.mean(0)-centre,
                           (np.quantile(points,[.1,.5,.9],axis=0)-centre).ravel()]).tolist()

def physical(pair, first, last, render=False):
    conn = pilot.pb.connect(pilot.pb.DIRECT)
    begin = time.perf_counter()
    try:
        scene = pilot.Scene(*pair)
        initial_hash = hashlib.sha256(scene.initial.tobytes()).hexdigest()
        pick, place = scene.initial[[0,24]].copy()
        scene.grasp(0)
        scene.go(pick+[0,0,.01])
        direction=place-pick
        direction[2]=0
        scene.go(scene.position+.012*direction/np.linalg.norm(direction)+[0,0,.018])
        start=scene.position.copy()
        obs0=observe(scene)
        if callable(first):
            first=first(obs0)
        apex=(start+place)/2
        height,inward=APEX[first]
        apex[0]+=inward
        apex[2]=height
        pilot.follow(scene,[start,apex])
        obs1=observe(scene)
        frames=[scene.rgb()] if render else []
        if callable(last):
            last=last(obs0,obs1,first)
        if BEND[last]==0:
            pilot.follow(scene,[apex,place])
        else:
            steps=max(1,int(np.linalg.norm(place-apex)/.03))
            for t in range(1,steps+1):
                u=t/steps
                waypoint=apex+(place-apex)*u
                waypoint[0]+=BEND[last]*np.sin(np.pi*u)
                scene.go(waypoint)
        scene.release()
        if render:
            frames.append(scene.rgb())
            Image.fromarray(np.concatenate(frames,axis=1)).save(OUT/f"fold-{key(pair)}-{first}-{last}.png")
        score=pilot.overlap(scene)
        return dict(cloth=pair,first=first,last=last,start=obs0,mid=obs1,
                    iou=score,initial=initial_hash,seconds=time.perf_counter()-begin)
    finally:
        pilot.pb.disconnect(conn)

def record(spec):
    pair,i,j=spec
    dest=OUT/"bank"/f"{key(pair)}-{i}-{j}.json"
    if not dest.exists():
        row=physical(pair,i,j,pair==VALID[0])
        atomic_json(dest,row)

def main():
    import json
    (OUT/"bank").mkdir(parents=True,exist_ok=True)
    specs=[(p,i,j) for p in [*SOURCE,*VALID] for i in range(3) for j in range(3)]
    begin=time.perf_counter()
    with ProcessPoolExecutor(max_workers=int(os.environ["SLURM_CPUS_PER_TASK"]),mp_context=mp.get_context("fork")) as pool:
        for n,_ in enumerate(pool.map(record,specs),1):
            if n%18==0: print(n,flush=True)
    rows=[json.loads(f.read_text()) for f in sorted((OUT/"bank").glob("*.json"))]
    assert len(rows)==180
    for p in [*SOURCE,*VALID]:
        group=[r for r in rows if tuple(r["cloth"])==p]
        assert len({r["initial"] for r in group})==1
        assert len({tuple(r["start"]) for r in group})==1
        for i in range(3):
            assert len({tuple(r["mid"]) for r in group if r["first"]==i})==1
    atomic_json(OUT/"bank.json",dict(train_materials=SOURCE,validation_materials=VALID,
                folds=len(rows),wall_seconds=time.perf_counter()-begin,cpu_rollout_seconds=sum(r["seconds"] for r in rows)))

if __name__=="__main__":
    main()
