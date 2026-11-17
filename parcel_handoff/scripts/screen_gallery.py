"""Render-only comparison sheets from saved clean RGB; no new simulation."""
import json
from pathlib import Path
from PIL import Image,ImageDraw


def main():
    base=Path('parcel_handoff/runs/screen');dest=Path('parcel_handoff/results/screen')
    selection=json.loads((dest/'selection.json').read_text());action=selection['shared_ranking'][0]
    canvas=Image.new('RGB',(1280,9*260),'white');d=ImageDraw.Draw(canvas)
    for i,setting in enumerate(selection['settings']):
        ep=base/f'{setting}-{action}';m=json.loads((ep/'manifest.json').read_text())
        for j,t in enumerate([.3,.5,1.,3.]):
            f=min(m['frames'],key=lambda f:abs(f['t']-t));canvas.paste(Image.open(ep/f['path']),(j*320,i*260))
            d.text((j*320+3,i*260+240),f'{setting} t={f["t"]:.2f} retained={m["retained"]}',fill='black')
    canvas.save(dest/'shared-sequences.png')
    for fi in range(3):
        sheet=Image.new('RGB',(1600,2340),'white')
        for ri in range(3):
            panel=Image.open(dest/f'f{fi}-r{ri}.png').convert('RGB');draw=ImageDraw.Draw(panel)
            for k in range(15):
                x=(k%5)*320;y=(k//5)*260
                draw.rectangle((x+320*(.5-.2/.9),y+120-.15*320/.9,
                                x+320*(.5+.2/.9),y+120+.15*320/.9),outline=(20,80,240),width=2)
            sheet.paste(panel,(0,ri*780))
        sheet.save(dest/f'friction-{fi}-diagnostic.png')

if __name__=='__main__':main()
