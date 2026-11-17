"""Read-only numerical/visual audit and annotated replays from saved clean RGB."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path('cable_tip_control')


def project(points,cfg):
    points=np.asarray(points);f=cfg['height']/2/np.tan(np.deg2rad(20))
    return np.column_stack([cfg['width']/2+f*(points[:,0]-.35)/3,cfg['height']/2-f*(points[:,1]+.2)/3])


def track(image,cfg,color='tip'):
    a=np.asarray(image).astype(float)
    mask=(a[:,:,0]>100)&(a[:,:,0]>1.8*a[:,:,1])&(a[:,:,0]>1.8*a[:,:,2]) if color=='tip' else (a[:,:,0]>100)&(a[:,:,1]>80)&(a[:,:,2]<.5*a[:,:,1])
    yy,xx=np.where(mask)
    if len(xx)<2:return None
    f=cfg['height']/2/np.tan(np.deg2rad(20))
    return [float(.35+(xx.mean()-cfg['width']/2)*3/f),float(-.2-(yy.mean()-cfg['height']/2)*3/f)]


def replay(ep,dest,goal=1):
    m=json.loads((ep/'manifest.json').read_text());trace=json.loads((ep/'trace.json').read_text());cfg=m['config']
    target=np.asarray(cfg['targets'][goal]);center=project([target],cfg)[0];radius=.05*cfg['height']/2/np.tan(np.deg2rad(20))/3
    frames=[]
    for fr in m['frames']:
        image=Image.open(ep/fr['path']).convert('RGB');d=ImageDraw.Draw(image)
        d.ellipse((center[0]-radius,center[1]-radius,center[0]+radius,center[1]+radius),outline='white',width=2)
        eligible=[r for r in trace if .3<=r['t']<=min(fr['t'],1.3)]
        if len(eligible)>1:d.line([tuple(x) for x in project([[r['tip'][0],r['tip'][2]] for r in eligible],cfg)],fill='orange',width=2)
        d.text((15,15),f"{ep.name} | task t={fr['t']:.3f}s | scoring [.30,1.30] | disk 5 cm",fill='white')
        if 'goals' in m:d.text((15,38),f"goal {goal}: min {m['goals'][goal]['distance_cm']:.2f} cm (whole eligible trace)",fill='white')
        frames.append(image)
    if frames:
        frames[0].save(dest,save_all=True,append_images=frames[1:],duration=17,loop=0)
    return frames


def audit(stage):
    base=ROOT/'runs'/stage;dest=ROOT/'results'/stage;dest.mkdir(parents=True,exist_ok=True)
    ledger=json.loads((base/'ledger.json').read_text());rows=[];audit_rows=[]
    for e in ledger['episodes']:
        if e['state']!='complete':raise ValueError('Incomplete or failed episode remains in ledger')
        ep=base/e['id'];m=json.loads((ep/'manifest.json').read_text());tr=json.loads((ep/'trace.json').read_text());cfg=m['config']
        for g,result in enumerate(m.get('goals',[])):
            rows.append(dict(episode=e['id'],cable=m['case'].get('cable_id','reference'),action=m['case'].get('action',{}).get('id'),
                             perturbation=m['case'].get('perturbation',{}).get('id'),goal=g,**result))
        measurements=[];errors=[]
        for fr in m['frames']:
            measured=track(Image.open(ep/fr['path']),cfg)
            if measured is not None:
                actual=tr[round(fr['t']/cfg['dt'])]['tip'];errors.append(float(np.linalg.norm(np.asarray(measured)-np.array(actual)[[0,2]])))
                measurements.append(dict(t=fr['t'],xz=measured))
        x=np.array([r['xz'][0] for r in measurements])
        audit_rows.append(dict(episode=e['id'],frames=len(m['frames']),tracked_frames=len(measurements),
            max_rgb_error_m=max(errors) if errors else None,tip_x_span_m=float(np.ptp(x)) if len(x) else None,
            tracking_error_m=m['max_tracking_error_m'],prefix_hash=m['prefix_hash'],wall_seconds=m['wall_seconds'],measurements=measurements))
    (dest/'outcomes.json').write_text(json.dumps(rows,indent=2)+'\n')
    (dest/'audit.json').write_text(json.dumps(audit_rows,indent=2)+'\n')
    (dest/'ledger.json').write_text(json.dumps(ledger,indent=2)+'\n')
    if rows:
        with (dest/'outcomes.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    return rows,audit_rows


def main():
    p=argparse.ArgumentParser();p.add_argument('stage');a=p.parse_args();rows,checks=audit(a.stage)
    print(json.dumps(dict(episodes=len(checks),max_tracking_error_m=max(x['tracking_error_m'] for x in checks),
        wall_seconds=sum(x['wall_seconds'] for x in checks),min_distances=[min((r['distance_cm'] for r in rows if r['goal']==g),default=None) for g in range(3)]),indent=2))
    if a.stage=='setup':
        eligible=[r for r in rows if r['goal']==1];ranked=sorted(eligible,key=lambda r:r['distance_cm'])
        hit=ranked[0];near=min(eligible,key=lambda r:abs(r['distance_cm']-5.1))
        for label,row in [('hit',hit),('near',near)]:
            replay(ROOT/'runs/setup'/row['episode'],ROOT/'results/setup'/f'{label}-overlay.webp')
        canvas=Image.new('RGB',(960,720),'black');d=ImageDraw.Draw(canvas)
        for i,row in enumerate(ranked):
            ep=ROOT/'runs/setup'/row['episode'];m=json.loads((ep/'manifest.json').read_text());fr=min(m['frames'],key=lambda f:abs(f['t']-row['closest_time']))
            im=Image.open(ep/fr['path']).resize((320,240));canvas.paste(im,((i%3)*320,(i//3)*240))
            d.text(((i%3)*320+3,(i//3)*240+4),f"{row['action']} g1 {row['distance_cm']:.2f}cm",fill='white')
        canvas.save(ROOT/'results/setup/actions.png')

if __name__=='__main__':main()
