"""Audit the resolved probe camera against development diagnostics."""
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw


def main():
    base=Path('parcel_handoff/runs/probe-resolution-v1');dest=Path('parcel_handoff/results/probe-resolution-v1')
    dest.mkdir(parents=True,exist_ok=True)
    ledger=json.loads((base/'ledger.json').read_text());assert len(ledger['episodes'])==18
    rows=[];canvas=Image.new('RGB',(1280,9*180),'white');draw=ImageDraw.Draw(canvas)
    initial={};passed=True
    for entry in ledger['episodes']:
        assert entry['state']=='complete'
        ep=entry['id'];m=json.loads((base/ep/'manifest.json').read_text());tr=json.loads((base/ep/'diagnostics.json').read_text())
        old=json.loads((Path('parcel_handoff/runs/smoke-v1')/ep/'diagnostics.json').read_text())
        frames=m['frames'];feature=m['rgb_features'];kind=m['case']['kind']
        row=dict(id=ep,case=m['case'],feature=feature,trace_unchanged=(tr==old),
            max_position_error_m=max(max(abs(f['track']['x']-tr[round(f['t']/m['config']['dt'])]['position'][0]),
                abs(f['track']['z']-tr[round(f['t']/m['config']['dt'])]['position'][2])) for f in frames),
            max_rotation_rad=float(max(2*np.arccos(min(1,abs(r['quaternion'][3]))) for r in tr)))
        initial.setdefault(kind,set()).add(hashlib.sha256((base/ep/frames[0]['path']).read_bytes()).hexdigest())
        if kind=='slide':
            assert feature['valid']; end=feature['fit_window'][1]
            sel=[r for r in tr if r['t']<=end+1e-10]
            a=float(-2*np.polyfit([r['t'] for r in sel],[r['position'][0] for r in sel],2)[0])
            row.update(diagnostic_deceleration=a,relative_error=abs(feature['deceleration']-a)/a)
            row['measurement_gate']=row['relative_error']<.1 and row['max_rotation_rad']<.05 and all(f['track']['valid'] for f in frames)
            passed=passed and row['measurement_gate'] and row['trace_unchanged']
        else:
            first=next(i for i,r in enumerate(tr) if 'coupon' in r['contacts'])
            # First actual rebound peak before second impact (development audit only).
            peak=first
            for i in range(first+1,len(tr)-1):
                if tr[i]['velocity'][2]>0 and tr[i+1]['velocity'][2]<=0:peak=i+1;break
            row.update(diagnostic_first_contact=tr[first]['t'],diagnostic_rebound_height=tr[peak]['position'][2]-tr[first]['position'][2])
        rows.append(row)
        i=int(ep.split('-')[1][1:])*3+int(ep.split('-')[2][1:])
        for col,t in ([(0,0),(1,.1)] if kind=='slide' else [(2,.133333),(3,.22)]):
            f=min(frames,key=lambda f:abs(f['t']-t));im=Image.open(base/ep/f['path']).resize((320,160))
            canvas.paste(im,(col*320,i*180));draw.text((col*320+3,i*180+160),f'{ep} t={f["t"]:.3f}',fill='black')
    audit=dict(passed=passed,initial_rgb_identical_by_probe={k:len(v)==1 for k,v in initial.items()},rows=rows,
               wall_seconds=sum(e['result']['wall_seconds'] for e in ledger['episodes']))
    (dest/'audit.json').write_text(json.dumps(audit,indent=2)+'\n');(dest/'ledger.json').write_text(json.dumps(ledger,indent=2)+'\n')
    canvas.save(dest/'probes.png');print(json.dumps(audit,indent=2))

if __name__=='__main__':main()
