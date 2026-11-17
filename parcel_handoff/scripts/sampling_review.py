"""Audit saved RGB measurements; simulator traces never enter the RGB estimator."""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from parcel_handoff.rgb import features


def main():
    base=Path('parcel_handoff/runs/sampling-240-v1')
    old=Path('parcel_handoff/runs/smoke-v1')
    dest=Path('parcel_handoff/results/sampling-240-v1');dest.mkdir(parents=True,exist_ok=True)
    ledger=json.loads((base/'ledger.json').read_text())
    if len(ledger['episodes'])!=9 or any(e['state']!='complete' for e in ledger['episodes']):
        raise ValueError('Collect all nine reserved slides first')
    rows=[]
    canvas=Image.new('RGB',(1280,780),'white'); draw=ImageDraw.Draw(canvas)
    for entry in ledger['episodes']:
        ep=entry['id'];m=json.loads((base/ep/'manifest.json').read_text());tr=json.loads((base/ep/'diagnostics.json').read_text())
        prior=json.loads((old/ep/'diagnostics.json').read_text())
        row=dict(id=ep,friction=m['case']['friction'],restitution=m['case']['restitution'],rates={},
                 trace_identical_to_60hz=(tr==prior),wall_seconds=m['wall_seconds'])
        for hz,stride in [(60,4),(120,2),(240,1)]:
            frames=m['frames'][::stride];f=features('slide',frames);a=dict(rgb=f)
            if f['valid']:
                end=f['fit_window'][1];selected=[r for r in tr if r['t']<=end+1e-10]
                co=np.polyfit([r['t'] for r in selected],[r['position'][0] for r in selected],2)
                a['diagnostic_deceleration_same_window']=float(-2*co[0]);a['relative_error']=float(abs(f['deceleration']+2*co[0])/abs(2*co[0]))
                a['fit_frames']=sum(f['t']<=end+1e-10 for f in frames)
            row['rates'][str(hz)]=a
        row['max_centroid_error_m']=max(abs(f['track']['x']-tr[i]['position'][0]) for i,f in enumerate(m['frames']))
        row['max_rotation_rad']=float(max(2*np.arccos(min(1,abs(r['quaternion'][3]))) for r in tr))
        rows.append(row)
        if ep.endswith('r0'):
            i=int(ep.split('-')[1][1:])
            for j,step in enumerate([0,4,8,12]):
                f=m['frames'][step];canvas.paste(Image.open(base/ep/f['path']),(j*320,i*260))
                draw.text((j*320+4,i*260+240),f"friction={row['friction']} t={f['t']:.4f}s",fill='black')
    (dest/'audit.json').write_text(json.dumps(rows,indent=2)+'\n')
    (dest/'ledger.json').write_text(json.dumps(ledger,indent=2)+'\n')
    canvas.save(dest/'early-slide-frames.png')
    for row in rows:
        if row['id'].endswith('r0'):print(json.dumps(row,indent=2))
    print('total seconds',sum(r['wall_seconds'] for r in rows))

if __name__=='__main__':main()
