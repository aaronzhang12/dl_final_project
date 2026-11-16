"""Actual side RGB paired with a labeled particle cutaway and dose/time trace."""
import argparse,json,os,shutil,csv
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/liquid-matplotlib')
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--episodes',nargs='*');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
try:font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',18);small=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',15)
except OSError:font=small=ImageFont.load_default()
paths=[p for p in sorted(a.root.glob('e*/manifest.json')) if not a.episodes or p.parent.name in a.episodes]
settings=sorted({json.loads(p.read_text())['case']['viscosity'] for p in paths});rows=[];fig,axes=plt.subplots(1,len(settings),figsize=(4*len(settings),4),sharey=True,squeeze=False);axes=axes[0];cards=[]
for path in paths:
 r=json.loads(path.read_text());assert r['valid'];case=r['case'];v=case['viscosity'];h=case['hold'];g=np.load(path.parent/'geometry.npz');trace=r['trace'];times=np.array([t['t'] for t in trace]);dose=np.array([t['receiver'] for t in trace]);ret=case['ramp']+h
 holdtail=[t['receiver'] for t in trace if t['phase']=='hold' and t['t']>=ret-2]
 row=dict(setting=v,hold_s=h,dose=r['metrics']['receiver'],source=r['metrics']['source'],outside=r['metrics']['outside'],signed_error=r['metrics']['signed_error'],afterflow=r['metrics']['afterflow'],elapsed=r['metrics']['elapsed'],last_two_hold_seconds_gain=holdtail[-1]-holdtail[0] if holdtail else 0,endpoint_range=r['endpoint_receiver_range_pp'],start_sha256=r['start_sha256']);rows.append(row)
 ax=axes[settings.index(v)];ax.plot(times,dose,label='{} s hold'.format(h),linestyle='-' if h==8 else '--');ax.axhline(50,color='gray',ls=':');ax.set(title='Setting {}'.format(v),xlabel='Time from tilt start (s)',ylim=(0,60),xlim=(0,14));ax.grid(alpha=.25);ax.legend();axes[0].set_ylabel('Receiver dose (% initial fill)')
 # Display at up to fifteen fps; original capture timestamps set playback speed.
 frames={f['t']:f for f in r['diagnostic_frames']};stride=2 if r.get('capture_fps',30)>15 else 1;selected=[f for j,f in enumerate(sorted(frames.values(),key=lambda f:f['t'])) if j%stride==0];selected.append(sorted(frames.values(),key=lambda f:f['t'])[-1]);selected=list({f['t']:f for f in selected}.values());images=[]
 for f in selected:
  t=f['t'];idx=int(np.argmin(abs(times-t)));positions=g['positions'][idx];shapes=g['shapes'][idx];info=trace[idx]
  im=Image.new('RGB',(960,700),'white');d=ImageDraw.Draw(im)
  d.text((15,8),'ACTUAL SIDE RGB',fill='#222222',font=font);d.text((495,8),'PARTICLE CUTAWAY — DIAGNOSTIC, NOT RGB',fill='#222222',font=small)
  im.paste(Image.open(path.parent/f['path']),(0,40))
  def xy(x,y):return (int(500+(x+.23)*550),int(505-y*550))
  masks=[]
  for offset,dx,b in ((0,.2452,.045),(5,.2152,.04)):
   x,y,z,w=shapes[offset,6:10];rot=np.array([[1-2*(y*y+z*z),2*(x*y-z*w)],[2*(x*y+z*w),1-2*(x*x+z*z)]])
   origin=shapes[offset,:2];local=(positions[:,:2]-origin)@rot
   inside=(abs(local[:,0])<=dx/2)&(abs(positions[:,2])<=dx/2)&(local[:,1]>=b/2)&(local[:,1]<=.22);masks.append(inside)
   for xmin,xmax,ymin,ymax in [(-dx/2-b,dx/2+b,-b/2,b/2),(-dx/2-b,-dx/2,0,.22),(dx/2,dx/2+b,0,.22)]:
    polygon=np.array([[xmin,ymin],[xmax,ymin],[xmax,ymax],[xmin,ymax]])@rot.T+origin
    d.polygon([xy(*point) for point in polygon],fill='#bbbbbb',outline='#777777')
  assert [int(masks[0].sum()),int(masks[1].sum()),int((~(masks[0]|masks[1])).sum())]==info['counts']
  for pos,src,rec in zip(positions,masks[0],masks[1]):
   color='#2474b5' if src else ('#109572' if rec else '#e47c21');x,y=xy(pos[0],pos[1]);d.ellipse((x-1,y-1,x+1,y+1),fill=color)
  d.text((495,520),'Blue: source   Green: receiver   Orange: outside/in transit',fill='#333333',font=small)
  d.text((15,545),'Setting {} | {}° | hold {} s | t={:.2f} s | {}'.format(v,case['angle'],h,t,f['phase']),fill='#222222',font=font)
  d.text((15,571),'Receiver {:.2f}%    Source {:.2f}%    Outside/in transit {:.2f}%'.format(info['receiver'],info['source'],info['outside']),fill='#222222',font=font)
  left,right,top,bottom=75,925,610,675
  pt=lambda tt,dd:(left+tt/14*(right-left),bottom-dd/60*(bottom-top))
  d.line([pt(0,0),pt(14,0)],fill='#555555');d.line([pt(0,50),pt(14,50)],fill='#888888');d.text((5,pt(0,50)[1]-7),'50%',fill='#444444',font=small)
  d.line([pt(float(tt),float(dd)) for tt,dd in zip(times,dose)],fill='#2576aa',width=2);d.line([(pt(t,0)[0],top),(pt(t,0)[0],bottom)],fill='#d04c30',width=2)
  d.text((left,680),'0 s',fill='#333333',font=small);d.text((right-30,680),'14 s',fill='#333333',font=small)
  images.append(im)
 name='setting-{}-hold-{}.webp'.format(v,h);durations=[max(10,round((b['t']-a['t'])*1000)) for a,b in zip(selected,selected[1:])]+[1000]
 images[0].save(a.output/name,save_all=True,append_images=images[1:],duration=durations,loop=0,lossless=False,quality=85,method=4)
 # Verify diagnostic classifications agree with recorded counts at each animation sample.
 for f in selected:
  idx=int(np.argmin(abs(times-f['t'])));assert sum(trace[idx]['counts'])==1152
 still=images[min(range(len(selected)),key=lambda i:abs(selected[i]['t']-1.8))];still.save(a.output/('setting-{}-hold-{}-flow.png'.format(v,h)))
 cards.append('<article><h2>Setting {} · {}-second hold</h2><img src="{}"><p>Final dose {:.2f}%; outside {:.2f}%. <a href="{}">Open animation</a></p></article>'.format(v,h,name,row['dose'],row['outside'],name))
fig.suptitle('Recorded dose traces for selected pours');fig.tight_layout();fig.savefig(a.output/'dose-time.png',dpi=180)
(a.output/'summary.json').write_text(json.dumps(rows,indent=2))
with (a.output/'metrics.csv').open('w') as f:
 writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
(a.output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Liquid duration diagnostic</title><style>body{font:17px system-ui;background:#f2f4f6;margin:25px}article{background:white;padding:18px;margin:20px 0;max-width:1000px}img{width:100%;max-width:1200px}p{max-width:1000px}</style><h1>Selected actual pours and diagnostics</h1><p>Left: actual simulator RGB. Right: recorded particles projected through cut-away walls, explicitly privileged diagnostics. Orange particles during flow can be in transit; final outside liquid is reported separately. Neither cup walls nor physics were changed.</p><img src="dose-time.png">'+''.join(cards))
print(json.dumps(rows,indent=2))
