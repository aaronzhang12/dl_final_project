"""Exploratory RGB-only boundary cue, fixed rule across the three smoke clips."""
import json,math,os
from pathlib import Path
import numpy as np
from PIL import Image
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/liquid-matplotlib')
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse
p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();root=a.root
results=[];fig,ax=plt.subplots(figsize=(7,4))
for path in sorted(root.glob('*probe*/manifest.json')):
 r=json.loads(path.read_text());trace=[];peak=None;frames={f['t']:f for f in r['frames']}
 for t,f in sorted(frames.items()):
  # Saved-state replay has a stale renderer at t=0 before the first physics step.
  # Keep that frame in raw clips; exclude t=0 for EVERY clip's cue measurement.
  if t==0:continue
  rgb=np.array(Image.open(path.parent/f['path'])).astype(float)
  mask=(rgb[:,:,2]-rgb[:,:,0]>8)&(rgb[:,:,1]-rgb[:,:,0]>3)
  xs=[];ys=[]
  for x in range(155,225):
   found=np.flatnonzero(mask[120:280,x])+120
   if len(found):xs.append(x);ys.append(found[0])
  if len(xs)<40:raise ValueError('Surface not visible under common rule')
  slope=float(np.polyfit(xs,ys,1)[0]);trace.append(dict(t=t,slope=slope,height_difference_px=70*slope))
  if abs(t-.75)<.001:
   rim=[]
   for x in xs:
    white=np.flatnonzero(rgb[210:275,x].min(1)>235)+210
    if not len(white):raise ValueError('Rim not identifiable')
    rim.append(white[-1])
   rim_slope=float(np.polyfit(xs,rim,1)[0]);peak=dict(surface_slope=slope,rim_slope=rim_slope,relative_projected_angle_degrees=math.degrees(math.atan(slope)-math.atan(rim_slope)))
 baseline=np.mean([v['height_difference_px'] for v in trace if v['t']<=.25])
 recovery=[dict(t=v['t']-1.5,deviation_px=float(v['height_difference_px']-baseline)) for v in trace if v['t']>=1.5]
 times={}
 for threshold in (.5,1.,2.):
  times[str(threshold)]=next((v['t'] for i,v in enumerate(recovery) if all(abs(w['deviation_px'])<=threshold for w in recovery[i:])),None)
 results.append(dict(viscosity=r['case']['viscosity'],repeat=r['case']['repeat'],peak=peak,level_time_by_pixel_resolution=times,recovery=recovery))
 ax.plot([v['t'] for v in recovery],[v['deviation_px'] for v in recovery],label='setting {} r{}'.format(r['case']['viscosity'],r['case']['repeat']),linestyle='-' if r['case']['repeat']==0 else '--')
ax.axhspan(-1,1,color='gray',alpha=.15,label='±1 pixel across 70 columns');ax.set(xlabel='Time after cup returns upright (s)',ylabel='Fitted surface-boundary height difference (pixels)',title='Exploratory RGB cue: fixed measurement rule');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(str(root/'rgb-cue.png'),dpi=180)
(root/'rgb-cue.json').write_text(json.dumps(results,indent=2));print(json.dumps([{k:v for k,v in r.items() if k!='recovery'} for r in results],indent=2))
