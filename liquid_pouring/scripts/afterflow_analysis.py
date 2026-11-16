"""Descriptive flow rules and matched executed-return audit; no new simulation."""
import json,csv,itertools,os
from pathlib import Path
import numpy as np
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/liquid-matplotlib')
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'liquid_pouring/results/afterflow-audit';rows=json.loads((OUT/'returns.json').read_text());variants=[('full',0),('full',-.001),('full',.001),('full',-.0033),('full',.0033),('side_rim',-.0033),('side_rim',.0033)]
models={'constant':[],'level':['level'],'level+flow05':['level','flow_0.05'],'level+flow10':['level','flow_0.1'],'level+flow20':['level','flow_0.2'],'level+flow05+flow20':['level','flow_0.05','flow_0.2']};scores=[];predictions=[];pairs=[];example=[]
for mode,margin in variants:
 unique=list({r['fingerprint']:r for r in rows if r['mask']==mode and r['margin']==margin and abs(r['angle']-83.5)<1e-6}.values())
 for scope in ['feedback','all83.5','decision_band']:
  g=[r for r in unique if (scope!='feedback' or r['kind']=='feedback') and (scope!='decision_band' or 20<=r['level']<=46)]
  for name,keys in models.items():
   X=np.array([[1]+[r[k] for k in keys] for r in g]);y=np.array([r['afterflow'] for r in g]);errors=[]
   for v in [2,10,50,100]:
    test=np.array([r['viscosity']==v for r in g]);beta=np.linalg.lstsq(X[~test],y[~test],rcond=None)[0];pred=X[test]@beta;errors.extend(pred-y[test])
    for r,hat in zip([r for r,t in zip(g,test) if t],pred):predictions.append(dict(mask=mode,margin=margin,scope=scope,model=name,path=r['path'],viscosity=v,cutoff=r['cutoff'],actual=r['afterflow'],prediction=float(hat),error=float(hat-r['afterflow'])))
   scores.append(dict(mask=mode,margin=margin,scope=scope,model=name,n=len(g),leave_setting_out_mae=float(np.mean(np.abs(errors))),leave_setting_out_max_error=float(np.max(np.abs(errors)))))
 # Audit matching explicitly across levels and flow windows; thresholds are descriptive, not success tolerances.
 for window in ['0.05','0.1','0.2','all']:
  for a,b in itertools.combinations(unique,2):
   if a['viscosity']==b['viscosity'] or not(20<=a['level']<=46 and 20<=b['level']<=46):continue
   windows=['0.05','0.1','0.2'] if window=='all' else [window]
   if abs(a['level']-b['level'])<=1 and all(abs(a['flow_'+w]-b['flow_'+w])<=10 for w in windows):pairs.append(dict(mask=mode,margin=margin,window=window,path_a=a['path'],path_b=b['path'],v_a=a['viscosity'],v_b=b['viscosity'],level_difference=a['level']-b['level'],flow05_difference=a['flow_0.05']-b['flow_0.05'],flow10_difference=a['flow_0.1']-b['flow_0.1'],flow20_difference=a['flow_0.2']-b['flow_0.2'],afterflow_difference=a['afterflow']-b['afterflow']))
 for label,va,vb,cut in [('short_window_confound',10,50,25),('remaining_difference',2,50,45)]:
  a=next(r for r in unique if r['kind']=='feedback' and r['viscosity']==va and r['cutoff']==cut);b=next(r for r in unique if r['kind']=='feedback' and r['viscosity']==vb and r['cutoff']==cut)
  example.append(dict(example=label,mask=mode,margin=margin,a=a,b=b,difference=a['afterflow']-b['afterflow']))
for name,data in [('scores',scores),('predictions',predictions),('matched_pairs',pairs),('examples',example)]:
 (OUT/(name+'.json')).write_text(json.dumps(data,indent=2))
 if name!='examples':
  with (OUT/(name+'.csv')).open('w') as f:
   w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
nom=list({r['fingerprint']:r for r in rows if r['margin']==0 and r['kind']=='feedback'}.values());fig,axes=plt.subplots(1,3,figsize=(13,4))
for vi,v in enumerate([2,10,50,100]):
 g=sorted([r for r in nom if r['viscosity']==v],key=lambda r:r['level']);axes[0].plot([r['level'] for r in g],[r['afterflow'] for r in g],'-o',color='C'+str(vi),label='setting '+str(v));axes[1].plot([r['level'] for r in g],[r['flow_0.2'] for r in g],'-o',color='C'+str(vi))
 p=[r for r in predictions if r['mask']=='full' and r['margin']==0 and r['scope']=='feedback' and r['model']=='level+flow20' and r['viscosity']==v];axes[2].plot([r['cutoff'] for r in p],[-r['error'] for r in p],'-o',color='C'+str(vi))
axes[0].set(xlabel='Receiver at executed return (%)',ylabel='Observed afterflow (pp)',title='Same 83.5° / 1.6 s return');axes[0].legend();axes[1].set(xlabel='Receiver at executed return (%)',ylabel='Pre-return net influx (pp/s)',title='Measured trailing 0.20 s');axes[2].set(xlabel='Executed cutoff (%)',ylabel='Actual minus predicted afterflow (pp)',title='Level + 0.20 s flow rule\nleave-one-setting-out diagnostic');axes[2].axhline(0,color='gray',ls=':')
for ax in axes:ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(OUT/'afterflow.png',dpi=180)
print('Nominal feedback diagnostic:')
for r in scores:
 if r['scope']=='feedback' and r['mask']=='full' and r['margin']==0:print(r['model'],r['leave_setting_out_mae'])
# Verify every primary comparison actually executes the same angular return path.
motions=set()
for r in {x['fingerprint']:x for x in rows if x['margin']==0 and abs(x['angle']-83.5)<1e-6}.values():
 m=json.loads((ROOT/r['path']).read_text());t=m['trace'];ret=[z for z in t if z['phase']=='return'];motions.add(tuple((round(z['t']-r['return_time'],6),tuple(round(p,9) for p in z['pose'])) for z in ret))
assert len(motions)==1;print('All 48 primary executed returns share the same 160-step actual pose sequence.')
