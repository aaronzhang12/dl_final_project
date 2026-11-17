"""Generate reproducible fixed plans without reading outcomes."""
import json
from pathlib import Path
import numpy as np
from cable_tip_control.sim import actions


def main():
    base=Path('cable_tip_control/configs');cfg=json.loads((base/'pilot.json').read_text());acts=actions();rng=np.random.default_rng(cfg['seed'])
    cables=[dict(id=f'k{i}-d{j}',stiffness=cfg['reference_stiffness']*k,damping=cfg['reference_damping']*d)
            for i,k in enumerate(cfg['multipliers']) for j,d in enumerate(cfg['multipliers'])]
    perturbations={phase:{c['id']:[dict(id=f'{phase}-{c["id"]}-{r}',angle=float(rng.uniform(-np.pi/60,np.pi/60)),speed_gain=float(rng.uniform(.98,1.02))) for r in range(3)] for c in cables} for phase in ('development','confirmation')}
    setup=[dict(id=f'reference-{a["id"]}',kind='task',stiffness=cfg['reference_stiffness'],damping=cfg['reference_damping'],action=a,capture='full') for a in acts]
    probes=[]
    for c in cables:
        for kind in ('probe','decay'):
            angle=float(rng.uniform(-np.pi/60,np.pi/60)) if kind=='probe' else np.pi/60
            probes.append(dict(**c,cable_id=c['id'],kind=kind,capture='full',perturbation=dict(angle=angle,speed_gain=1)))
            probes[-1]['id']=f'{c["id"]}-{kind}'
    dev=[dict(**c,cable_id=c['id'],kind='task',action=a,perturbation=pert,capture='opening' if ri==0 else 'none')
         for c in cables for ri,pert in enumerate(perturbations['development'][c['id']]) for a in acts]
    for c in dev:c['id']=f'{c["cable_id"]}-{c["perturbation"]["id"]}-{c["action"]["id"]}'
    numerical=[dict(c,config_override={'dt':.001},capture='none') for c in dev if c['cable_id'] in ('k0-d0','k1-d1','k2-d2') and c['perturbation']['id'].endswith('-0')]
    for c in numerical:c['id']='halfstep-'+c['id']
    outputs={'perturbations.json':perturbations,'setup.json':dict(stage='setup',config=cfg,cases=setup),
        'probes.json':dict(stage='probes',config=cfg,cables=cables,cases=probes),
        'development.json':dict(stage='development',config=cfg,cables=cables,actions=acts,cases=dev),
        'numerical.json':dict(stage='numerical',config=cfg,cables=cables,actions=acts,cases=numerical)}
    for name,data in outputs.items():
        path=base/name
        if path.exists() and json.loads(path.read_text())!=data:raise ValueError('Do not overwrite frozen plans')
        path.write_text(json.dumps(data,indent=2)+'\n')
if __name__=='__main__':main()
