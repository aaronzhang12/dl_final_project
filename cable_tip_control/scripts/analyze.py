"""Select on development only, prepare matched fresh executions, then evaluate."""
import argparse
import json
from pathlib import Path
import numpy as np
from .review import audit
ROOT=Path('cable_tip_control')


def select():
    rows,checks=audit('development');plan=json.loads((ROOT/'configs/development.json').read_text());cables=plan['cables'];acts=plan['actions']
    y=np.empty((9,9,3,3))
    for i,c in enumerate(cables):
        for j,a in enumerate(acts):
            for r in range(3):
                found=[x for x in rows if x['cable']==c['id'] and x['action']==a['id'] and x['perturbation'].endswith(f'-{r}')]
                if len(found)!=3:raise ValueError('Missing or duplicated goal labels')
                for x in found:y[i,j,r,x['goal']]=x['distance_cm']
    shared=np.argmin(y.mean(axis=(0,2)),axis=0);oracle=np.argmin(y.mean(axis=2),axis=1)
    prefix={}
    for e in json.loads((ROOT/'runs/development/ledger.json').read_text())['episodes']:
        c=e['result']['case'];prefix.setdefault((c['cable_id'],c['perturbation']['id']),set()).add(e['result']['prefix_hash'])
    if not all(len(v)==1 for v in prefix.values()):raise ValueError('Common prefix check failed')
    table=json.loads((ROOT/'configs/perturbations.json').read_text());cases={};assignments=[]
    for i,c in enumerate(cables):
        for r,pert in enumerate(table['confirmation'][c['id']]):
            for g in range(3):
                for strategy,j in [('shared',int(shared[g])),('configuration_aware',int(oracle[i,g]))]:
                    a=acts[j];eid=f'{c["id"]}-{pert["id"]}-{a["id"]}'
                    cases[eid]=dict(c,id=eid,cable_id=c['id'],kind='task',action=a,perturbation=pert,capture='none')
                    assignments.append(dict(strategy=strategy,cable=c['id'],repeat=r,goal=g,action=a['id'],episode=eid))
    result=dict(shared=[acts[j]['id'] for j in shared],oracle={c['id']:[acts[j]['id'] for j in oracle[i]] for i,c in enumerate(cables)},
        development_distances_cm=y.tolist(),common_prefix_groups=len(prefix),common_prefix_pass=True,
        selected_development_shared_mean_cm=float(np.mean([y[i,shared[g],r,g] for i in range(9) for r in range(3) for g in range(3)])),
        selected_development_oracle_mean_cm=float(np.mean([y[i,oracle[i,g],r,g] for i in range(9) for r in range(3) for g in range(3)])),
        attainable_cells=int(np.sum(np.min(y.mean(axis=2),axis=1)<=5)),unique_confirmation_episodes=len(cases),virtual_strategy_goals=len(assignments))
    (ROOT/'results/development/selection.json').write_text(json.dumps(result,indent=2)+'\n')
    conf=dict(stage='confirmation',config=plan['config'],cases=list(cases.values()),assignments=assignments,selection=result)
    path=ROOT/'configs/confirmation.json'
    if path.exists() and json.loads(path.read_text())!=conf:raise ValueError('Frozen confirmation plan differs')
    path.write_text(json.dumps(conf,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='development_distances_cm'},indent=2))


def evaluate():
    rows,_=audit('confirmation');plan=json.loads((ROOT/'configs/confirmation.json').read_text());lookup={(r['episode'],r['goal']):r for r in rows}
    assigned=[dict(a,**{k:lookup[a['episode'],a['goal']][k] for k in ('distance_cm','hits','closest_time','first_entry')}) for a in plan['assignments']]
    summaries={}
    for strategy in ('shared','configuration_aware'):
        subset=[r for r in assigned if r['strategy']==strategy];values=np.array([r['distance_cm'] for r in subset])
        summaries[strategy]=dict(mean_cm=float(values.mean()),median_cm=float(np.median(values)),
            hit_rates={str(radius):float(np.mean([r['hits'][str(radius)] for r in subset])) for radius in (.025,.05,.075)},
            goal_means_cm=[float(np.mean([r['distance_cm'] for r in subset if r['goal']==g])) for g in range(3)])
    paired=[]
    for cable in plan['selection']['oracle']:
        for g in range(3):
            for rep in range(3):
                pair={r['strategy']:r['distance_cm'] for r in assigned if r['cable']==cable and r['goal']==g and r['repeat']==rep}
                paired.append(dict(cable=cable,goal=g,repeat=rep,gain_cm=pair['shared']-pair['configuration_aware']))
    summaries['paired']=dict(mean_gain_cm=float(np.mean([r['gain_cm'] for r in paired])),
        cable_mean_gains_cm={c:float(np.mean([r['gain_cm'] for r in paired if r['cable']==c])) for c in plan['selection']['oracle']},
        repeat_mean_gains_cm=[float(np.mean([r['gain_cm'] for r in paired if r['repeat']==rpt])) for rpt in range(3)],
        positive_pairs=sum(r['gain_cm']>1e-8 for r in paired),negative_pairs=sum(r['gain_cm']< -1e-8 for r in paired),ties=sum(abs(r['gain_cm'])<=1e-8 for r in paired))
    dest=ROOT/'results/confirmation';(dest/'assigned.json').write_text(json.dumps(assigned,indent=2)+'\n');(dest/'paired.json').write_text(json.dumps(paired,indent=2)+'\n');(dest/'summary.json').write_text(json.dumps(summaries,indent=2)+'\n')
    print(json.dumps(summaries,indent=2))


def numerical():
    rows,_=audit('numerical');dev=json.loads((ROOT/'results/development/outcomes.json').read_text());lookup={(r['episode'],r['goal']):r for r in dev};differences=[]
    for r in rows:
        source=lookup[r['episode'].removeprefix('halfstep-'),r['goal']]
        differences.append(dict(episode=source['episode'],goal=r['goal'],cable=r['cable'],action=r['action'],coarse_cm=source['distance_cm'],fine_cm=r['distance_cm'],difference_cm=r['distance_cm']-source['distance_cm']))
    rankings=[]
    for c in sorted(set(r['cable'] for r in differences)):
        for g in range(3):
            subset=[r for r in differences if r['cable']==c and r['goal']==g];coarse=min(subset,key=lambda r:r['coarse_cm']);fine=min(subset,key=lambda r:r['fine_cm'])
            rankings.append(dict(cable=c,goal=g,coarse_best=coarse['action'],fine_best=fine['action'],fine_regret_cm=coarse['fine_cm']-fine['fine_cm']))
    result=dict(mean_absolute_difference_cm=float(np.mean([abs(r['difference_cm']) for r in differences])),max_absolute_difference_cm=max(abs(r['difference_cm']) for r in differences),rankings=rankings,differences=differences)
    (ROOT/'results/numerical/comparison.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='differences'},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('operation',choices=['select','evaluate','numerical']);a=p.parse_args();globals()[a.operation]()
