import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw

root=Path('parcel_handoff');plan=json.loads((root/'configs/screen.json').read_text());ledger=json.loads((root/'runs/screen/ledger.json').read_text())
assert len(ledger['episodes'])==135 and all(e['state']=='complete' for e in ledger['episodes'])
actions=plan['actions'];settings=plan['settings'];A=len(actions);S=len(settings)
lookup={(e['case']['setting_id'],e['case']['action']['id']):e for e in ledger['episodes']}
y=np.array([[lookup[(s['id'],a['id'])]['result']['retained'] for a in actions] for s in settings],dtype=float)
neighbors=[]
for j in range(A):
 r,c=divmod(j,5);neighbors.append([rr*5+cc for rr,cc in [(r-1,c),(r+1,c),(r,c-1),(r,c+1)] if 0<=rr<3 and 0<=cc<5])
def ranking(indices, subset):
 return sorted(indices,key=lambda j:(-float(y[subset,j].sum()),-float(y[np.ix_(subset,neighbors[j])].mean()),actions[j]['speed'],actions[j]['id']))
shared=ranking(range(A),list(range(S)))
joint=[ranking(range(A),[i])[0] for i in range(S)]
speed=[]
for angle in range(3):
 chosen=[ranking(range(angle*5,(angle+1)*5),[i])[0] for i in range(S)]
 speed.append(chosen)
angle_ranking=sorted(range(3),key=lambda k:(-sum(y[i,j] for i,j in enumerate(speed[k])),
 -np.mean([y[i,neighbors[j]].mean() for i,j in enumerate(speed[k])]),np.mean([actions[j]['speed'] for j in speed[k]]),k))
chosen_speed=speed[angle_ranking[0]]
summary=dict(settings=[s['id'] for s in settings],actions=actions,retention=y.astype(int).tolist(),
 shared_ranking=[actions[j]['id'] for j in shared],joint=[actions[j]['id'] for j in joint],
 speed_only=[actions[j]['id'] for j in chosen_speed],shared_angle=actions[chosen_speed[0]]['angle'],
 nominal_shared=int(y[:,shared[0]].sum()),nominal_joint=int(sum(y[i,j] for i,j in enumerate(joint))),
 nominal_speed_only=int(sum(y[i,j] for i,j in enumerate(chosen_speed))),
 settings_without_success=[settings[i]['id'] for i in range(S) if not y[i].any()],
 misses_without_contact=sum(e['result']['outcome']=='no_tray_contact' for e in ledger['episodes']))
dest=root/'results/screen';dest.mkdir(parents=True,exist_ok=True);(dest/'selection.json').write_text(json.dumps(summary,indent=2)+'\n')
canvas=Image.new('RGB',(1080,420),'white');d=ImageDraw.Draw(canvas)
d.text((8,8),'Nominal retention: green = retained; grey = failed. Columns angle / ballistic aim (m).',fill='black')
for j,a in enumerate(actions):d.text((115+j*62,35),f"{a['angle']}/{a['id'].split('x')[1]}",fill='black')
for i,s in enumerate(settings):
 d.text((5,70+i*35),s['id'],fill='black')
 for j in range(A):
  x=115+j*62;yy=65+i*35;d.rectangle((x,yy,x+55,yy+26),fill=('#4aab68' if y[i,j] else '#dadada'));d.text((x+20,yy+6),str(int(y[i,j])),fill='black')
canvas.save(dest/'retention-map.png');print(json.dumps(summary,indent=2))
# Preparation is deliberately disabled if the specification's feasibility gate fails.
if summary['settings_without_success']:
 print('STOP: at least one setting has no successful action in the frozen family')
else:
 table=json.loads((root/'configs/perturbations.json').read_text());cases=[]
 for i,s in enumerate(settings):
  for j in shared[:3]:
   for err in table['development'][s['id']]:
    cases.append(dict(id=f"{s['id']}-{actions[j]['id']}-{err['id']}",kind='launch',setting_id=s['id'],
       friction=s['friction'],restitution=s['restitution'],action=actions[j],perturbation=err))
 dev=dict(stage='development',config=plan['config'],settings=settings,actions=[actions[j] for j in shared[:3]],cases=cases)
 (root/'configs/development.json').write_text(json.dumps(dev,indent=2)+'\n')
