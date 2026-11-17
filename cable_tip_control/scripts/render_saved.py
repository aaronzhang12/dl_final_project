"""Render saved MuJoCo states without rerunning physics; clean RGB and overlays separate."""
import argparse
import json
from pathlib import Path
import numpy as np
import mujoco
from PIL import Image,ImageDraw
from cable_tip_control.sim import Cable
from .review import project
ROOT=Path('cable_tip_control')


def render(stage,episode,goal=1):
    ep=ROOT/'runs'/stage/episode;m=json.loads((ep/'manifest.json').read_text());tr=json.loads((ep/'trace.json').read_text());cfg=m['config'];case=m['case']
    cable=Cable(cfg,case['stiffness'],case['damping']);clean=[];overlays=[]
    dest=ROOT/'results/replays';dest.mkdir(parents=True,exist_ok=True)
    center=project([cfg['targets'][goal]],cfg)[0];radius=.05*cfg['height']/2/np.tan(np.deg2rad(20))/3
    try:
        for k in range(round(cfg['horizon']*cfg['fps'])+1):
            idx=round(k/cfg['fps']/cfg['dt']);r=tr[idx];cable.data.qpos[:]=r['qpos'];cable.data.qvel[:]=r['qvel'];cable.data.time=r['t'];mujoco.mj_forward(cable.model,cable.data)
            if np.max(np.abs(cable.data.site('tip').xpos-r['tip']))>1e-10:raise ValueError('Saved-state render mismatch')
            im=Image.fromarray(cable.rgb());clean.append(im);im=im.copy();d=ImageDraw.Draw(im)
            d.ellipse((center[0]-radius,center[1]-radius,center[0]+radius,center[1]+radius),outline='white',width=2)
            pts=[x for x in tr[:idx+1] if .3<=x['t']<=1.3]
            if len(pts)>1:d.line([tuple(x) for x in project([[p['tip'][0],p['tip'][2]] for p in pts],cfg)],fill='orange',width=2)
            d.text((10,10),f'{episode} | t={r["t"]:.3f} | goal {goal}, r=5cm',fill='white')
            d.text((10,32),f'Closest in [.30,1.30]: {m["goals"][goal]["distance_cm"]:.2f} cm',fill='white');overlays.append(im)
        for name,frames in [('clean',clean),('overlay',overlays)]:
            frames[0].save(dest/f'{episode}-{name}.webp',save_all=True,append_images=frames[1:],duration=17,loop=0)
        # Preserve aspect ratio in the static four-frame sheet.
        contact=Image.new('RGB',(1280,960),'black')
        for i,t in enumerate([.3,.6,.9,1.3]):contact.paste(overlays[round(t*cfg['fps'])].resize((640,480)),((i%2)*640,(i//2)*480))
        contact.save(dest/f'{episode}.png')
        (dest/f'{episode}.json').write_text(json.dumps(dict(source=str(ep),goal=goal,render_only=True,physics_steps=0),indent=2)+'\n')
    finally:cable.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage');p.add_argument('episodes',nargs='+');p.add_argument('--goal',type=int,default=1);a=p.parse_args()
    for ep in a.episodes:render(a.stage,ep,a.goal)
