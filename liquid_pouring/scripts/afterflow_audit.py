"""Read-only audit of observed afterflow at actually executed return commands."""
import csv,hashlib,json,os
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'liquid_pouring/results/afterflow-audit';OUT.mkdir(exist_ok=True)
rows=[];excluded=[]
for path in sorted((ROOT/'liquid_pouring/runs').glob('**/screen/e*/manifest.json')):
 r=json.loads(path.read_text());c=r['case'];trace=r.get('trace',[])
 if c['kind']=='probe':continue
 indices=[i for i,t in enumerate(trace) if t['phase']=='return']
 if not r.get('valid') or not indices:
  excluded.append(dict(path=str(path.relative_to(ROOT)),reason=r.get('error','No completed executed return')));continue
 i=indices[0]-1;t0=trace[i]['t'];g=np.load(path.parent/'geometry.npz');positions=g['positions'];shapes=g['shapes'];times=np.array([t['t'] for t in trace]);pre=np.flatnonzero((times>=t0-.200001)&(times<=t0));selected=list(pre)+[len(trace)-1]
 # Same observed complete trace + liquid/motion: reproducibility duplicate, not another sample.
 fingerprint=hashlib.sha256(json.dumps([c['viscosity'],c['ramp'],c.get('source_y'),[(t['t'],t['counts'],t['pose']) for t in trace]],sort_keys=True).encode()).hexdigest()
 base=dict(path=str(path.relative_to(ROOT)),job=path.parents[2].name,episode=path.parent.name,kind=c['kind'],viscosity=c['viscosity'],repeat=c['repeat'],hold=c['hold'],cutoff=c.get('cutoff'),angle=np.degrees(trace[i]['pose'][2]),ramp=c['ramp'],return_time=t0,first_return_sample=trace[i+1]['t'],fingerprint=fingerprint,logged_afterflow=r['metrics']['afterflow'])
 for mode,margin in [('full',0),('full',-.001),('full',.001),('full',-.0033),('full',.0033),('side_rim',-.0033),('side_rim',.0033)]:
  masks=[]
  for j in selected:
   sh=shapes[j];x,y,z,w=sh[5,6:10];rot=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
   loc=(positions[j]-sh[5,:3])@rot;dx=np.linalg.norm(sh[7,:3]-sh[6,:3])-.04;dz=np.linalg.norm(sh[9,:3]-sh[8,:3])-.04
   masks.append((abs(loc[:,0])<=dx/2+margin)&(abs(loc[:,2])<=dz/2+margin)&(loc[:,1]>=.02-(margin if mode=='full' else 0))&(loc[:,1]<=.22+margin))
  masks=np.array(masks);dose=masks.mean(1)*100;d=dict(base,mask=mode,margin=margin,level=dose[-2],final=dose[-1],afterflow=dose[-1]-dose[-2])
  if margin==0:
   assert abs(d['afterflow']-base['logged_afterflow'])<1e-9
   assert abs(d['level']-trace[i]['receiver'])<1e-9
  for window in [.05,.1,.2]:
   j=int(np.argmin(abs(times[pre]-(t0-window))));duration=t0-times[pre[j]];key=str(window)
   d['flow_'+key]=(dose[-2]-dose[j])/duration
   recent=masks[j:-1];d['influx_'+key]=np.sum((~recent[:-1])&recent[1:])*100/1152/duration;d['outflux_'+key]=np.sum(recent[:-1]&(~recent[1:]))*100/1152/duration
  rows.append(d)
 g.close()
(OUT/'returns.json').write_text(json.dumps(rows,indent=2));(OUT/'excluded.json').write_text(json.dumps(excluded,indent=2))
with (OUT/'returns.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
nom=[r for r in rows if r['margin']==0];unique={r['fingerprint']:r for r in nom};print('Executed returns',len(nom),'unique observable traces',len(unique),'excluded',len(excluded))
from collections import Counter
print('Angles',Counter(round(r['angle'],3) for r in unique.values()))
for r in unique.values():
 if r['kind']=='feedback':print(r['viscosity'],r['cutoff'],'L',round(r['level'],2),'q',round(r['flow_0.1'],2),'A',round(r['afterflow'],2))
