"""Freeze bounded launch plans and perturbations before inspecting scored outcomes."""
import json
from pathlib import Path
import numpy as np
from parcel_handoff.sim import actions


def main():
    base=Path('parcel_handoff/configs')
    cfg=json.loads((base/'smoke.json').read_text());cfg['frame_strides']={'launch':8}
    cfg['diagnostic_top']=True
    candidates=actions();settings=[dict(id=f'f{i}-r{j}',friction=f,restitution=r)
        for i,f in enumerate(cfg['frictions']) for j,r in enumerate(cfg['restitutions'])]
    rng=np.random.default_rng(17012026)
    perturbations={}
    for phase,n in [('development',2),('confirmation',3)]:
        perturbations[phase]={}
        for setting in settings:
            perturbations[phase][setting['id']]=[dict(id=f'{phase}-{setting["id"]}-{k}',
                dy=float(rng.uniform(-.005,.005)),dz=float(rng.uniform(-.005,.005)),
                yaw=float(rng.uniform(-np.deg2rad(2),np.deg2rad(2))),speed_scale=float(rng.uniform(.98,1.02))) for k in range(n)]
    plans={
        'perturbations.json':perturbations,
        'screen.json':dict(stage='screen',config=cfg,actions=candidates,settings=settings,
            cases=[dict(id=f'{s["id"]}-{a["id"]}',kind='launch',setting_id=s['id'],friction=s['friction'],restitution=s['restitution'],action=a)
                   for s in settings for a in candidates]),
        'feasibility.json':dict(stage='feasibility',config=cfg,cases=[
            dict(id=f'{label}-{hz}',kind='launch',friction=.4,restitution=r,action=candidates[index],
                 config_override=dict(dt=1/hz,frame_strides={'launch':hz//30}))
            for label,index,r in [('candidate-success',11,.4),('hard-bounce',2,.75),('near-threshold',12,.4)] for hz in (240,480)])}
    for name,plan in plans.items():
        path=base/name
        if path.exists() and json.loads(path.read_text())!=plan:raise ValueError(f'Refuse to replace {path}')
        path.write_text(json.dumps(plan,indent=2)+'\n')

if __name__=='__main__':main()
