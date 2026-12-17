"""Measure fixed controls and the full protocol's steady GPU cost without tuning on tests."""
import hashlib
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from protocol import BASE, TEST, HISTORICAL, atomic_json, key

def fixed_fold(spec):
    from collect import pilot
    cohort, cloth, i, arm = spec
    dest = BASE/"results"/"fixed"
    dest.mkdir(exist_ok=True, parents=True)
    out = dest/f"{cohort}-{key(cloth)}-r00-{arm}.json"
    if out.exists():
        return
    connection = pilot.pb.connect(pilot.pb.DIRECT)
    try:
        scene = pilot.Scene(*cloth)
        score,*_ = pilot.fold(scene,.08 if arm=="triangle" else .04,
                              0 if arm=="triangle" else .06,arm=="shared")
        atomic_json(out,dict(cohort=cohort,cloth=cloth,rep=0,seed=73000+i,arm=arm,
            probe_owner=None,iou=float(score),initial_sha256=hashlib.sha256(scene.initial.tobytes()).hexdigest(),
            path=[]))
    finally:
        pilot.pb.disconnect(connection)

def rate():
    import torch
    from network import Dynamics
    from train import Corpus, objective
    torch.manual_seed(1234)
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(1)
    data = Corpus("smoke")
    model = Dynamics().cuda()
    opt = torch.optim.Adam(model.parameters(),lr=.001)
    rng = np.random.default_rng(7171)
    times = []
    for _ in range(12):
        clock = time.monotonic()
        opt.zero_grad(set_to_none=True)
        for micro in range(4):
            batch = data.batch(rng.integers(len(data.windows),size=8),True)
            (objective(model,*batch,None)/4).backward()
        opt.step()
        torch.cuda.synchronize()
        times.append(time.monotonic()-clock)
    row=dict(gpu=torch.cuda.get_device_name(), seconds_per_32_windows=times,
             steady_median=float(np.median(times[2:])), peak_bytes=torch.cuda.max_memory_allocated(),
             debug_only=True)
    atomic_json(BASE/"results/rate.json",row)
    print(row)

if __name__=="__main__":
    if sys.argv[1]=="rate":
        rate()
    else:
        specs=[(cohort,c,i,a) for cohort,group in (("fresh",TEST),("historical",HISTORICAL))
               for i,c in enumerate(group) for a in ("shared","triangle")]
        with ProcessPoolExecutor(max_workers=int(os.environ["SLURM_CPUS_PER_TASK"]),
                                 mp_context=mp.get_context("fork")) as pool:
            list(pool.map(fixed_fold,specs))
