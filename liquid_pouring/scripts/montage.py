"""Contact sheet of actual simulation frames, with review-only labels."""
import argparse,json,math
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--phase',default='final');p.add_argument('--view',default='primary');p.add_argument('--output',required=True,type=Path);p.add_argument('--kind',default='pour');a=p.parse_args()
records=[]
for path in sorted(a.root.glob('e*/manifest.json')):
 r=json.loads(path.read_text())
 if r['valid'] and r['case']['kind']==a.kind:records.append((path.parent,r))
cols=min(6,len(records));canvas=Image.new('RGB',(cols*250,math.ceil(len(records)/cols)*280),'white');d=ImageDraw.Draw(canvas)
try:font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',13)
except OSError:font=ImageFont.load_default()
for i,(root,r) in enumerate(records):
 frames=r['frames'] if a.view=='primary' else r.get('diagnostic_frames',[])
 available=[f for f in frames if f['phase']==a.phase]
 if not available:available=[min(frames,key=lambda f:abs(f['t']-r['case']['ramp']))]
 f=available[-1] if a.phase=='final' else available[0];c=r['case'];x=(i%cols)*250;y=(i//cols)*280
 motion='cutoff '+str(c['cutoff']) if c['kind']=='feedback' else 'h'+str(c['hold'])
 canvas.paste(Image.open(root/f['path']).resize((250,250)),(x,y+30));d.text((x+3,y+1),'v{} r{} a{} {} | {}'.format(c['viscosity'],c['repeat'],c['angle'],motion,f['phase']),font=font,fill='black')
 d.text((x+3,y+15),'dose {:.2f}% out {:.2f}%'.format(r['metrics']['receiver'],r['metrics']['outside']),font=font,fill='black')
a.output.parent.mkdir(parents=True,exist_ok=True);canvas.save(a.output)
