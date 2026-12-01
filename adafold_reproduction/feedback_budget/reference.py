"""Frozen, exploratory system comparison on the ten previously examined AdaFold test settings."""
import json
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
from statistics import mean
import sys
import time

import numpy as np
from protocol import BASE, TEST, key, atomic_json
from sim import OUT, physical

def execute(spec):
    p,a,b=spec
    dest=OUT/"reference"/f"{key(p)}-{a}-{b}.json"
    if not dest.is_file():
        atomic_json(dest,physical(p,a,b))

def join():
    import torch
    from learn import Trials,fit,Policy
    torch.set_num_threads(1)
    files=sorted((OUT/"reference").glob("*.json"))
    assert len(files)==90
    d=Trials(TEST,files)
    runs={}
    for mode in ("scorer","q"):
        runs[mode]=[d.evaluate(fit(d,mode,True,mode=="q",s)) for s in (2470,2471,2472)]
    actor=Policy("actor")
    actor.load_state_dict(torch.load(OUT/"actor.pt",map_location="cpu",weights_only=True))
    runs["actor"]=[d.evaluate(actor.eval())]
    base=BASE/"results/eval-paper"
    matched_starts=[];shared_delta=[]; materials=[]
    for i,p in enumerate(TEST):
        ref=json.loads((base/f"fresh-{key(p)}-r00-shared.json").read_text())
        planner=[json.loads((base/f"fresh-{key(p)}-r{k:02d}-paper.json").read_text()) for k in range(20)]
        outcomes=[d.index[p,a,b] for a in range(3) for b in range(3)]
        assert len({r["initial"] for r in outcomes})==1
        assert all(r["seed"]==73000+100*k+i and r["initial_sha256"]==ref["initial_sha256"] for k,r in enumerate(planner))
        same=ref["initial_sha256"]==outcomes[0]["initial"]
        matched_starts.append(same)
        shared_delta.append(outcomes[0]["iou"]-ref["iou"])
        row=dict(cloth=p,paper=mean(x["iou"] for x in planner),historical_shared=ref["iou"],
                 replayed_shared=outcomes[0]["iou"],matched_initial=same,
                 oracle=max(x["iou"] for x in outcomes))
        for method,replicates in runs.items():
            row[method]=mean(r[i]["iou"] for r in replicates)
        materials.append(row)
    scores={name:mean(r[name] for r in materials) for name in
            ("historical_shared","replayed_shared","paper","scorer","q","actor","oracle")}
    result=dict(means=scores,materials=materials,runs=runs,matched_initials=sum(matched_starts),
                mean_abs_shared_replay_difference=mean(map(abs,shared_delta)),
                max_abs_shared_replay_difference=max(map(abs,shared_delta)),exploratory=True)
    atomic_json(OUT/"reference.json",result)
    print(json.dumps({k:v for k,v in result.items() if k not in ("materials","runs")}),flush=True)

if __name__=="__main__":
    if sys.argv[1]=="fb-reference":
        (OUT/"reference").mkdir(exist_ok=True,parents=True)
        with ProcessPoolExecutor(max_workers=int(os.environ["SLURM_CPUS_PER_TASK"]),mp_context=mp.get_context("fork")) as pool:
            list(pool.map(execute,[(p,a,b) for p in TEST for a in range(3) for b in range(3)]))
    else:join()
