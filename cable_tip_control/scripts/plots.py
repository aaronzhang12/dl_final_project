"""Static pilot comparisons generated exclusively from saved outcomes."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path('cable_tip_control')


def main():
    selection=json.loads((ROOT/'results/development/selection.json').read_text());plan=json.loads((ROOT/'configs/development.json').read_text())
    data=np.array(selection['development_distances_cm']).mean(axis=2)
    canvas=Image.new('RGB',(1080,1100),'white');d=ImageDraw.Draw(canvas)
    for g in range(3):
        top=g*360;d.text((10,top+8),f'Goal {g}: {plan["config"]["targets"][g]} | mean closest-center distance, cm | shared {selection["shared"][g]}',fill='black')
        for j,a in enumerate(plan['actions']):d.text((120+j*100,top+35),a['id'],fill='black')
        for i,c in enumerate(plan['cables']):
            y=top+60+i*30;d.text((10,y+6),c['id'],fill='black')
            for j in range(9):
                v=data[i,j,g];fraction=min(v/20,1);color=(int(70+180*fraction),int(200-130*fraction),90)
                x=120+j*100;d.rectangle((x,y,x+93,y+25),fill=color);label=f'{v:.2f}'
                if plan['actions'][j]['id']==selection['oracle'][c['id']][g]:label+=' *'
                d.text((x+8,y+6),label,fill='black')
    canvas.save(ROOT/'results/development/distance-matrices.png')
    conf=ROOT/'results/confirmation/summary.json'
    if conf.exists():
        s=json.loads(conf.read_text());canvas=Image.new('RGB',(900,430),'white');d=ImageDraw.Draw(canvas)
        d.text((20,10),'Fresh matched starts: lower closest-center distance is better; all values in cm',fill='black')
        for g in range(3):
            y=55+g*110;d.text((20,y),f'Goal {g}',fill='black')
            for k,method in enumerate(('shared','configuration_aware')):
                value=s[method]['goal_means_cm'][g];yy=y+k*35;d.rectangle((190,yy,190+value*65,yy+23),fill=('steelblue' if k==0 else 'seagreen'));d.text((25,yy+15),method,fill='black');d.text((200+value*65,yy+5),f'{value:.3f}',fill='black')
        canvas.save(ROOT/'results/confirmation/goal-comparison.png')

if __name__=='__main__':main()
