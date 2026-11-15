"""Paired transfer and dose/spill curves; never trains or reads held-out data."""
import argparse,csv,json,os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/liquid-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();root=a.root
rows=[]
for path in root.glob('e*/manifest.json'):
 r=json.loads(path.read_text())
 if r['valid'] and r['case']['kind']=='pour':rows.append(dict(r['case'],**r['metrics'],boundary=r['boundary_sensitivity'],episode=path.parent.name))
fig,axes=plt.subplots(1,2,figsize=(10,4))
for v,col in zip((2,6,10),('tab:blue','tab:orange','tab:green')):
 for repeat,style in ((0,'-o'),(1,'--s')):
  group=sorted([r for r in rows if r['viscosity']==v and r['repeat']==repeat],key=lambda r:r['hold'])
  if not group:continue
  for ax,key in zip(axes,('receiver','outside')):ax.plot([r['hold'] for r in group],[r[key] for r in group],style,color=col,label='setting {} / replay {}'.format(v,repeat))
for ax,y in zip(axes,('Delivered dose (% initial fill)','Outside both cups (% initial fill)')):ax.set_xlabel('Hold time (s)');ax.set_ylabel(y);ax.grid(alpha=.3)
axes[0].axhline(50,color='black',ls=':',label='Target');axes[0].legend(fontsize=7);axes[0].set_ylim(0,55);axes[1].set_ylim(0,max(1,max((r['outside'] for r in rows),default=0)*1.1));fig.suptitle('Measured hold endpoints; connecting lines are guides only');fig.tight_layout();fig.savefig(str(root/'dose-curves.png'),dpi=180)
report={}
if {r['repeat'] for r in rows}=={0,1}:
 holds=sorted(set(r['hold'] for r in rows));resolution=100/1152
 def key(group):
  # Only use outside to resolve errors within one particle of the best error.
  best=min(sum(r['absolute_error'] for r in rs)/len(rs) for h,rs in group)
  eligible=[(h,rs) for h,rs in group if sum(r['absolute_error'] for r in rs)/len(rs)<=best+resolution]
  return min(eligible,key=lambda t:(sum(r['outside'] for r in t[1])/len(t[1]),t[0]))[0]
 for train,test in ((0,1),(1,0)):
  shared=key([(h,[r for r in rows if r['repeat']==train and r['hold']==h]) for h in holds])
  selected={v:key([(h,[r for r in rows if r['repeat']==train and r['hold']==h and r['viscosity']==v]) for h in holds]) for v in (2,6,10)}
  result=[]
  for v in (2,6,10):
   for method,h in [('shared',shared),('per_setting',selected[v])]:
    r=next(r for r in rows if r['repeat']==test and r['viscosity']==v and r['hold']==h);result.append(dict(method=method,**r))
  report['select_{}_evaluate_{}'.format(train,test)]=dict(shared_hold=shared,per_setting_holds=selected,outcomes=result)
(root/'transfer.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
