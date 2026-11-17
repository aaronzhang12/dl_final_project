"""Summarize actual launch outcomes and build retained/contact diagnostic sheets."""
import argparse
import json
from pathlib import Path
from PIL import Image, ImageDraw


def main():
    p=argparse.ArgumentParser();p.add_argument('stage');a=p.parse_args()
    base=Path('parcel_handoff/runs')/a.stage;dest=Path('parcel_handoff/results')/a.stage
    dest.mkdir(parents=True,exist_ok=True);ledger=json.loads((base/'ledger.json').read_text())
    assert all(e['state']=='complete' for e in ledger['episodes'])
    rows=[]
    for entry in ledger['episodes']:
        ep=entry['id'];m=json.loads((base/ep/'manifest.json').read_text())
        rows.append(dict(id=ep,case=m['case'],retained=m['retained'],outcome=m['outcome'],
            first_contact=m['first_tray_contact'],final=m['final'],diagnostics=m.get('launch_diagnostics'),wall_seconds=m['wall_seconds']))
    (dest/'outcomes.json').write_text(json.dumps(rows,indent=2)+'\n')
    (dest/'ledger.json').write_text(json.dumps(ledger,indent=2)+'\n')
    if a.stage=='feasibility':
        canvas=Image.new('RGB',(1280,len(rows)*260),'white');d=ImageDraw.Draw(canvas)
        for i,r in enumerate(rows):
            ep=base/r['id'];m=json.loads((ep/'manifest.json').read_text())
            for j,t in enumerate([.3,.5,1.,3.]):
                f=min(m['frames'],key=lambda f:abs(f['t']-t));canvas.paste(Image.open(ep/f['path']),(j*320,i*260))
                d.text((j*320+4,i*260+240),f"{r['id']} {f['t']:.2f} {r['retained']}",fill='black')
        canvas.save(dest/'sequences.png')
    else:
        for setting in ledger['plan']['settings']:
            selected=[r for r in rows if r['case']['setting_id']==setting['id']]
            canvas=Image.new('RGB',(1600,780),'white');d=ImageDraw.Draw(canvas)
            for i,r in enumerate(selected):
                ep=base/r['id'];m=json.loads((ep/'manifest.json').read_text());im=Image.open(ep/'top-final.png')
                canvas.paste(im.resize((320,240)),((i%5)*320,(i//5)*260))
                d.text(((i%5)*320+3,(i//5)*260+240),f"{r['case']['action']['id']} {'retained' if r['retained'] else r['outcome']}",fill='black')
            canvas.save(dest/f'{setting["id"]}.png')
    print(json.dumps(dict(episodes=len(rows),retained=sum(r['retained'] for r in rows),wall_seconds=sum(r['wall_seconds'] for r in rows)),indent=2))

if __name__=='__main__':main()
