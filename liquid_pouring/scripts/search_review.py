"""Search-stage figures and cross-replay analysis for arbitrary simulator settings."""
import argparse,csv,json,os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/liquid-matplotlib')
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();root=a.root
records=[json.loads(p.read_text()) for p in sorted(root.glob('e*/manifest.json'))]
rows=[]
for r in records:
 if not r['valid']:continue
 if r['case']['kind']=='probe':continue
 c=r['case'];m=r['metrics'];rows.append(dict(viscosity=c['viscosity'],repeat=c['repeat'],angle=c['angle'],hold=c['hold'],kind=c['kind'],cutoff=c.get('cutoff'),dose=m['receiver'],outside=m['outside'],source=m['source'],signed=m['signed_error'],absolute=m['absolute_error'],afterflow=m['afterflow'],elapsed=m['elapsed'],endpoint_range=r['endpoint_receiver_range_pp'],boundary=r['boundary_sensitivity']))
(root/'analysis.json').write_text(json.dumps(rows,indent=2))
with (root/'analysis.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=[k for k in rows[0] if k!='boundary'],lineterminator='\n');w.writeheader();w.writerows([{k:v for k,v in r.items() if k!='boundary'} for r in rows])
angles=sorted(set(r['angle'] for r in rows));fig,axes=plt.subplots(2,len(angles),figsize=(5*len(angles),7),squeeze=False)
for col,angle in enumerate(angles):
 for vi,v in enumerate(sorted(set(r['viscosity'] for r in rows))):
  for repeat in sorted(set(r['repeat'] for r in rows)):
   g=sorted([r for r in rows if r['angle']==angle and r['viscosity']==v and r['repeat']==repeat],key=lambda r:r['hold'])
   if not g:continue
   for ax,key in zip(axes[:,col],('dose','outside')):ax.plot([r['hold'] for r in g],[r[key] for r in g],'-o' if repeat==0 else '--s',color='C{}'.format(vi),label='v{} r{}'.format(v,repeat),markersize=5 if repeat==0 else 8,markerfacecolor='none' if repeat==1 else 'C{}'.format(vi))
 axes[0,col].axhline(50,color='gray',ls=':');axes[0,col].set(title='{}°'.format(angle),ylabel='Dose (% initial fill)',ylim=(0,100));axes[1,col].set(xlabel='Hold (s)',ylabel='Outside (% initial fill)',ylim=(0,max(1,max(r['outside'] for r in rows)*1.1)))
 for ax in axes[:,col]:ax.grid(alpha=.25);ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(root/'curves.png',dpi=160)
transfer={}
if len(angles)==1 and set(r['repeat'] for r in rows)=={0,1} and all(r['kind']=='pour' for r in rows):
 vs=sorted(set(r['viscosity'] for r in rows));holds=sorted(set(r['hold'] for r in rows));resolution=100/1152
 def choose(groups):
  scored=[(h,sum(r['absolute'] for r in g)/len(g),sum(r['outside'] for r in g)/len(g)) for h,g in groups];best=min(v[1] for v in scored)
  return min([v for v in scored if v[1]<=best+resolution],key=lambda v:(v[2],v[1],v[0]))[0]
 for train,test in ((0,1),(1,0)):
  shared=choose([(h,[r for r in rows if r['repeat']==train and r['hold']==h]) for h in holds])
  per={v:choose([(h,[r for r in rows if r['repeat']==train and r['hold']==h and r['viscosity']==v]) for h in holds]) for v in vs}
  evaluated={}
  for method in ('shared','per_setting'):
   group=[next(r for r in rows if r['repeat']==test and r['viscosity']==v and r['hold']==(shared if method=='shared' else per[v])) for v in vs]
   evaluated[method]=dict(mean_absolute=sum(r['absolute'] for r in group)/len(group),mean_outside=sum(r['outside'] for r in group)/len(group),outcomes=group)
  transfer['{}-to-{}'.format(train,test)]=dict(shared_hold=shared,per_setting_holds=per,evaluation=evaluated)
(root/'transfer.json').write_text(json.dumps(transfer,indent=2))
print(json.dumps(rows,indent=2));print('TRANSFER',json.dumps(transfer,indent=2))
