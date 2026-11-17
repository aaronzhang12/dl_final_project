"""Bounded local smoke, with write-ahead reservations and immutable episode IDs."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time
import numpy as np
from PIL import Image
from .sim import Scene, actions, p
from .rgb import track, features

ROOT=Path(__file__).resolve().parents[1]

def write(path,data):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(data,indent=2)); tmp.replace(path)

def digest(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()

def episode(cfg,case,dest):
    start=time.monotonic(); kind=case['kind']; scene=Scene(cfg,case['friction'],case['restitution'],kind)
    try:
        pos=list(cfg['release']); velocity=[0,0,0]
        if kind=='slide': pos=[0,0,.0301]; velocity=[.6,0,0]
        elif kind=='drop': pos=[.25,0,.11]
        elif kind=='rest': pos=[.75,0,.0301]
        else: velocity=case['action']['velocity']
        perturbation=case.get('perturbation', {})
        pos[1]+=perturbation.get('dy',0);pos[2]+=perturbation.get('dz',0)
        velocity=[v*perturbation.get('speed_scale',1) for v in velocity]
        scene.reset(pos,velocity,perturbation.get('yaw',0))
        horizon={'slide':2.,'drop':1.2}.get(kind,cfg['horizon'])
        stride=cfg.get('frame_strides', {}).get(kind, 2 if kind=='drop' else 4 if kind=='slide' else 8)
        if not isinstance(stride, int) or stride < 1: raise ValueError('Invalid frame stride')
        trace=[]; frames=[]; images=[]; diagnostic_frames=[]
        for step in range(round(horizon/cfg['dt'])+1):
            t=step*cfg['dt']; state=scene.state(t); trace.append(state)
            if step%stride==0:
                rgb=scene.rgb(); filename=f'rgb/{step:05d}.png'; Image.fromarray(rgb).save(dest/filename, compress_level=1)
                frames.append(dict(t=t,path=filename,track=track(rgb,scene.span,scene.center)))
                images.append(Image.fromarray(rgb))
            if cfg.get('diagnostic_top') and step in {round(t/cfg['dt']) for t in (.3,.5,1.,horizon)}:
                filename='top-final.png' if step==round(horizon/cfg['dt']) else f'top-{step:05d}.png'
                Image.fromarray(scene.top_rgb()).save(dest/filename)
                diagnostic_frames.append(dict(t=t,path=filename))
            if step<round(horizon/cfg['dt']): p.stepSimulation()
        images[0].save(dest/'clip.webp',save_all=True,append_images=images[1:],duration=round(1000*stride*cfg['dt']),loop=0)
        tray_contacts=[r for r in trace if any('rim' in b or b=='tray_floor' for b in r['contacts'])]
        floor_contacts=[r for r in trace if 'tray_floor' in r['contacts']]
        dwell=[r for r in trace if r['t']>=horizon-cfg['dwell']]
        retained=all(r['settled'] for r in dwell)
        outcome='retained' if retained else 'tray_contact_without_retention' if tray_contacts else 'no_tray_contact'
        if tray_contacts and dwell[-1]['contained'] and dwell[-1]['supported'] and not retained: outcome='unresolved_late_settling'
        record=dict(case=case,config=cfg,config_hash=digest(cfg),contact=scene.contact,engine=p.getPhysicsEngineParameters(),
                    package_version=importlib.metadata.version('pybullet'),
                    binary_sha256=hashlib.sha256(Path(p.__file__).read_bytes()).hexdigest(),
                    initial=trace[0],final=trace[-1],
                    camera=dict(span=scene.span,center=scene.center,view=scene.view,projection=scene.projection),
                    frames=frames,diagnostic_frames=diagnostic_frames,first_tray_contact=tray_contacts[0] if tray_contacts else None,
                    first_floor_contact=floor_contacts[0] if floor_contacts else None,
                    retained=retained,outcome=outcome,wall_seconds=time.monotonic()-start)
        if kind in ('slide','drop'): record['rgb_features']=features(kind,frames)
        else:
            contact_index=round(tray_contacts[0]['t']/cfg['dt']) if tray_contacts else None
            floor_index=round(floor_contacts[0]['t']/cfg['dt']) if floor_contacts else None
            reason='retained' if retained else 'unresolved_late_settling' if outcome.startswith('unresolved') else None
            if reason is None:
                if not tray_contacts:
                    reason='lateral_miss' if abs(trace[-1]['position'][1])>.15 else 'short_miss' if trace[-1]['position'][0]<.55 else 'long_miss'
                elif any('rim' in b for b in tray_contacts[0]['contacts']) or any('rim' in b for b in trace[-1]['contacts']):reason='rim_interference'
                elif floor_index is not None:
                    reason='bounce_out' if max(r['velocity'][2] for r in trace[floor_index:])>.2 else 'skid_out'
                else: reason='unclassified_contact_escape'
            record['launch_diagnostics']=dict(reason=reason,reason_is_trace_heuristic=True,
                commanded_action=case.get('action'),perturbation=perturbation,
                actual_speed=float(np.linalg.norm(velocity)),
                actual_angle_degrees=float(np.degrees(np.arctan2(velocity[2],velocity[0]))),
                pre_contact=trace[max(0,contact_index-1)] if contact_index is not None else None,
                max_height_after_floor=max(r['position'][2] for r in trace[floor_index:]) if floor_index is not None else None,
                settle_time=(max((r['t'] for r in trace if not r['settled']),default=0)+cfg['dt']) if retained else None)
        write(dest/'diagnostics.json',trace); write(dest/'manifest.json',record)
        return {k:record[k] for k in ('case','outcome','retained','wall_seconds')} | {'rgb_features':record.get('rgb_features')}
    finally: scene.close()

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('command',choices=['doctor','smoke','report'])
    parser.add_argument('--output',default='parcel_handoff/runs/smoke-v1')
    parser.add_argument('--config', default='parcel_handoff/configs/smoke.json'); a=parser.parse_args()
    cfg=json.loads((ROOT/a.config).read_text())
    if a.command=='doctor':
        print(json.dumps(dict(pybullet=importlib.metadata.version('pybullet'),actions=actions()),indent=2));return
    base=ROOT/a.output; base.mkdir(parents=True,exist_ok=True)
    if a.command=='report':
        ledger=json.loads((base/'ledger.json').read_text())
        rows=[]
        for entry in ledger['episodes']:
            if entry['state']=='complete':
                m=json.loads((base/entry['id']/'manifest.json').read_text())
                rows.append(f"<h3>{entry['id']}</h3><img src='{entry['id']}/clip.webp'><pre>{json.dumps(m.get('rgb_features',m['outcome']),indent=2)}</pre>")
        (base/'index.html').write_text('<html><body><h1>Parcel smoke — development only</h1>'+''.join(rows)+'</body></html>'); return
    lock=base/'.lock'; fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        cases=[dict(id=f'{kind}-f{i}-r{j}',kind=kind,friction=f,restitution=r) for i,f in enumerate(cfg['frictions']) for j,r in enumerate(cfg['restitutions']) for kind in cfg.get('probe_kinds', ['slide','drop'])]
        if cfg.get('include_launch_smoke', True):
            cases += [dict(id='retained-fixture',kind='rest',friction=.4,restitution=.4)]
        for index in ((0,2,4,12) if cfg.get('include_launch_smoke', True) else ()):
            cases.append(dict(id=f'launch-{index}',kind='launch',friction=.4,restitution=.4,action=actions()[index]))
        source_hash=digest({p.name:p.read_text() for p in (ROOT/'parcel_handoff').glob('*.py')})
        lp=base/'ledger.json'
        ledger=json.loads(lp.read_text()) if lp.exists() else dict(config_hash=digest(cfg),source_hash=source_hash,phase=cfg['phase'],max_attempts=cfg['max_smoke_episodes'],episodes=[])
        if ledger['config_hash']!=digest(cfg) or ledger['source_hash']!=source_hash: raise ValueError('Resume provenance mismatch')
        for case in cases:
            existing=[e for e in ledger['episodes'] if e['id']==case['id']]
            if existing:
                if existing[0]['state']!='complete': raise ValueError('Unresolved attempt; explicit review required, no automatic retry')
                dest=base/case['id']
                if hashlib.sha256((dest/'manifest.json').read_bytes()).hexdigest()!=existing[0]['manifest_sha256']: raise ValueError('Manifest changed')
                continue
            if len(ledger['episodes'])>=ledger['max_attempts']: raise ValueError('Smoke cap exhausted')
            entry=dict(id=case['id'],state='reserved',case=case);ledger['episodes'].append(entry);write(lp,ledger)
            dest=base/case['id'];(dest/'rgb').mkdir(parents=True)
            try:
                result=episode(cfg,case,dest);entry.update(state='complete',result=result,manifest_sha256=hashlib.sha256((dest/'manifest.json').read_bytes()).hexdigest());print(json.dumps(result),flush=True)
            except Exception as exc:
                entry.update(state='failed',error=repr(exc));raise
            finally: write(lp,ledger)
    finally: os.close(fd);lock.unlink()

if __name__=='__main__': main()
