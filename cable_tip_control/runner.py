"""Bounded, resumable local CPU stages with immutable plans and failure accounting."""
import argparse
import hashlib
import json
import fcntl
import platform
import subprocess
import time
from pathlib import Path
import numpy as np
import mujoco
from PIL import Image
from .sim import Cable,command
from .judge import score
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'cable_tip_control/runs'
LIMITS=dict(setup=9,probes=18,development=243,numerical=27,confirmation=162)


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
def write(path,value):
    path=Path(path);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def episode(cfg,case,dest):
    start=time.perf_counter();kind=case.get('kind','task');pert=case.get('perturbation',{})
    cable=Cable(cfg,case['stiffness'],case['damping'],pert.get('angle',0));trace=[];frames=[]
    action=case.get('action',dict(A=0,D=.4));gain=pert.get('speed_gain',1)
    horizon=1.25 if kind=='probe' else 2. if kind=='decay' else cfg['horizon']
    n=round(horizon/cfg['dt']);capture=case.get('capture','none');fps=cfg['fps']
    frame_steps={round(k/fps/cfg['dt']) for k in range(round(horizon*fps)+1)}
    render_seconds=0.;images=[]
    try:
        for step in range(n+1):
            t=step*cfg['dt'];state=cable.state();state['t']=t
            state['command']=command(t,action,gain,kind);trace.append(state)
            if capture!='none' and step in frame_steps and (capture=='full' or t<=.30+1e-12):
                tick=time.perf_counter();rgb=cable.rgb();name=f'rgb/{step:05d}.png'
                Image.fromarray(rgb).save(dest/name,compress_level=1)
                frames.append(dict(t=t,path=name));images.append(Image.fromarray(rgb));render_seconds+=time.perf_counter()-tick
            if step<n:
                # Feed-forward damping compensation; actual hand remains a simulated actuated DOF.
                eps=1e-6;v=(command(t+eps,action,gain,kind)-command(t-eps,action,gain,kind))/(2*eps)
                cable.step(state['command'],v)
        if images:images[0].save(dest/'clean.webp',save_all=True,append_images=images[1:],duration=round(1000/fps),loop=0)
        tip=np.array([r['tip'] for r in trace]);times=[r['t'] for r in trace]
        error=max(abs(r['grip'][0]-r['command']) for r in trace)
        planar=float(np.max(np.abs(tip[:,1])))
        valid=bool(error<.005 and planar<1e-10 and np.isfinite(tip).all())
        record=dict(schema=1,case=case,config=cfg,config_hash=digest(cfg),mujoco_version=mujoco.__version__,
            platform=platform.platform(),xml_hash=hashlib.sha256(cable.xml.encode()).hexdigest(),
            valid=valid,invalid_reason=None if valid else 'tracking/planarity/nonfinite validation failed',
            max_tracking_error_m=error,max_tip_out_of_plane_m=planar,frames=frames,
            wall_seconds=time.perf_counter()-start,render_seconds=render_seconds,
            prefix_hash=digest([r for r in trace if r['t']<=.30+1e-12]),
            physical_seconds=horizon,initial_state=trace[0])
        if kind=='task':record['goals']=[dict(target=g,**score(times,tip[:,[0,2]],g,(.30,1.30),cfg['radii'])) for g in cfg['targets']]
        write(dest/'trace.json',trace);write(dest/'manifest.json',record);(dest/'scene.xml').write_text(cable.xml)
        if not valid:raise RuntimeError(record['invalid_reason'])
        return {k:record[k] for k in ('case','valid','wall_seconds','max_tracking_error_m','prefix_hash')} | {'goals':record.get('goals')}
    finally:cable.close()


def run(planpath):
    plan=json.loads(Path(planpath).read_text());stage=plan['stage'];cases=plan['cases'];cfg=plan['config']
    if stage not in LIMITS or not 1<=len(cases)<=LIMITS[stage]:raise ValueError('Stage cap exceeded')
    if len({c['id'] for c in cases})!=len(cases):raise ValueError('Duplicate IDs')
    BASE.mkdir(parents=True,exist_ok=True)
    with (BASE/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        registry_path=BASE/'registry.json';registry=json.loads(registry_path.read_text()) if registry_path.exists() else {}
        if registry.get('closed'):raise ValueError('Campaign closed')
        if stage in registry and registry[stage]!=digest(plan):raise ValueError('Existing stage plan differs; no automatic replacement')
        registry[stage]=digest(plan);write(registry_path,registry)
        source={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'cable_tip_control').glob('*.py')}
        base=BASE/stage;base.mkdir(exist_ok=True);lp=base/'ledger.json'
        ledger=json.loads(lp.read_text()) if lp.exists() else dict(stage=stage,plan=plan,plan_hash=digest(plan),source=source,
            source_hash=digest(source),commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),max_attempts=len(cases),episodes=[])
        if ledger['plan_hash']!=digest(plan) or ledger['source_hash']!=digest(source):raise ValueError('Resume provenance mismatch')
        for case in cases:
            if '/' in case['id'] or case['id'].startswith('.'):raise ValueError('Unsafe episode ID')
            prior=[e for e in ledger['episodes'] if e['id']==case['id']]
            dest=base/case['id']
            if prior:
                if prior[0]['state']!='complete':raise ValueError('Unresolved attempt; diagnose, no automatic retry')
                if hashlib.sha256((dest/'manifest.json').read_bytes()).hexdigest()!=prior[0]['manifest_hash']:raise ValueError('Manifest changed')
                continue
            if len(ledger['episodes'])>=ledger['max_attempts']:raise ValueError('Budget exhausted')
            entry=dict(id=case['id'],state='reserved');ledger['episodes'].append(entry);write(lp,ledger)
            (dest/'rgb').mkdir(parents=True)
            try:
                result=episode(dict(cfg,**case.get('config_override',{})),case,dest)
                entry.update(state='complete',result=result,manifest_hash=hashlib.sha256((dest/'manifest.json').read_bytes()).hexdigest())
                print(json.dumps(dict(id=case['id'],distances=[g['distance_cm'] for g in result['goals']] if result['goals'] else None)),flush=True)
            except Exception as exc:entry.update(state='failed',error=repr(exc));raise
            finally:write(lp,ledger)


def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',required=True);args=p.parse_args();run(args.plan)
if __name__=='__main__':main()
