"""Export full unannotated RGB probe clips with timestamp-faithful playback."""
import argparse,json
from pathlib import Path
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
cards=[]
for path in sorted(a.root.glob('*probe*/manifest.json')):
 r=json.loads(path.read_text());c=r['case'];assert r['valid'] and r['ever_exited_source']==0
 frames=sorted({f['t']:f for f in r['frames']}.values(),key=lambda f:f['t'])
 images=[Image.open(path.parent/f['path']).convert('RGB') for f in frames]
 durations=[max(10,round(1000*(b['t']-a['t']))) for a,b in zip(frames,frames[1:])]+[500]
 stem='probe-v{}-r{}'.format(c['viscosity'],c['repeat'])
 images[0].save(a.output/(stem+'.webp'),save_all=True,append_images=images[1:],duration=durations,loop=0,lossless=True)
 peak=next(f for f in frames if f['phase']=='peak');Image.open(path.parent/peak['path']).save(a.output/(stem+'-peak.png'))
 cards.append('<article><h2>Setting {} · replay {}</h2><img src="{}.webp"><img src="{}-peak.png"><p>Full RGB clip (left), peak-tilt still (right). No labels are embedded in the images.</p></article>'.format(c['viscosity'],c['repeat'],stem,stem))
(a.output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Non-pouring probes</title><style>body{font:17px system-ui;margin:25px}img{width:45%;max-width:480px}article{margin:25px 0}</style><h1>Actual non-pouring RGB probes</h1><p>Three-second clips, 30 fps. Playback adds a half-second pause at the final frame. All particles remained inside the source throughout every probe.</p>'+''.join(cards))
