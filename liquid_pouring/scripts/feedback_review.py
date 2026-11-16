"""Summarize privileged feedback separately from fixed-hold dosing curves."""
import argparse,json,csv,os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/liquid-matplotlib')
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();rows=[]
for path in sorted(a.root.glob('e*/manifest.json')):
 r=json.loads(path.read_text());c=r['case'];m=r['metrics'];assert r['valid'] and c['kind']=='feedback'
 rows.append(dict(viscosity=c['viscosity'],repeat=c['repeat'],cutoff=c['cutoff'],dose=m['receiver'],signed=m['signed_error'],absolute=m['absolute_error'],outside=m['outside'],source=m['source'],afterflow=m['afterflow'],elapsed=m['elapsed'],trigger=r.get('feedback_trigger'),reached=r['feedback_reached_cutoff'],endpoint_range=r['endpoint_receiver_range_pp']))
(a.root/'feedback.json').write_text(json.dumps(rows,indent=2))
with (a.root/'feedback.csv').open('w') as f:
 keys=[k for k in rows[0] if k!='trigger'];w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows([{k:r[k] for k in keys} for r in rows])
fig,axes=plt.subplots(1,2,figsize=(10,4))
for vi,v in enumerate(sorted({r['viscosity'] for r in rows})):
 g=sorted([r for r in rows if r['viscosity']==v],key=lambda r:r['cutoff'])
 for ax,key in zip(axes,('dose','elapsed')):ax.plot([r['cutoff'] for r in g],[r[key] for r in g],'-o',label='setting '+str(v),color='C'+str(vi))
axes[0].axhline(50,color='gray',ls=':');axes[0].set(ylabel='Final dose (% initial fill)');axes[1].set(ylabel='Complete elapsed time (s)')
for ax in axes:ax.set_xlabel('Privileged receiver-count cutoff (%)');ax.legend();ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(a.root/'feedback.png',dpi=160)
means=[]
for cutoff in sorted({r['cutoff'] for r in rows}):
 g=[r for r in rows if r['cutoff']==cutoff];mean=dict(cutoff=cutoff,absolute=sum(r['absolute'] for r in g)/len(g),outside=sum(r['outside'] for r in g)/len(g),elapsed=sum(r['elapsed'] for r in g)/len(g));means.append(mean)
best=min(m['absolute'] for m in means);chosen=min([m for m in means if m['absolute']<=best+100/1152],key=lambda m:(m['outside'],m['absolute'],m['cutoff']))
(a.root/'feedback-selection.json').write_text(json.dumps(dict(calibration=means,selected=chosen),indent=2));print(json.dumps(dict(calibration=means,selected=chosen),indent=2))
