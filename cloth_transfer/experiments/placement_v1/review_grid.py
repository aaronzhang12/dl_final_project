"""Offline placement review: show shape and placement separately, never call IoU success."""
import argparse,base64,hashlib,io,json,html
from pathlib import Path
import numpy as np
from PIL import Image
from footprint import topology,raster,scores


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--screen',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--allow-partial',action='store_true');args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True);rows=json.loads((args.screen/'summary.json').read_text());items=[]
    for r in rows:
        if not r['valid']:
            if args.allow_partial:continue
            raise ValueError('Invalid case: do not drop')
        ep=args.screen/r['episode'];g=dict(np.load(ep/'geometry.npz'));m=json.loads((ep/'manifest.json').read_text());items.append((r,ep,g,m))
    canonical=items[0][2]['canonical'];tri=topology(48,32)
    if any(not np.array_equal(g['canonical'],canonical) for r,ep,g,m in items):raise ValueError('Target differs')
    points=np.concatenate([canonical[:,[0,2]]]+[g['final'][:,[0,2]] for r,ep,g,m in items]);width=np.ptp(canonical[:,0]);spacing=width/512;origin=np.floor(points.min(0)/spacing-2)*spacing;size=np.ceil((points.max(0)-origin)/spacing+2).astype(int);shape=(int(size[1]),int(size[0]));target=raster(canonical[:,[0,2]],tri,origin,shape,spacing)
    records=[];cards=[]
    for r,ep,g,m in items:
        mask=raster(g['final'][:,[0,2]],tri,origin,shape,spacing);metric=scores(mask,target);metric.update(projected_area_ratio=float(mask.sum()/target.sum()),height_p95_p5=float((np.percentile(g['final'][:,1],95)-np.percentile(g['final'][:,1],5))/width),height_max=float(np.ptp(g['final'][:,1])/width))
        record=dict(source_job=r.get('source_job'),material=r['material'],action=r['variant'],repeat=r['repeat'],metrics=metric,usable='unreviewed',manifest_sha256=hashlib.sha256((ep/'manifest.json').read_bytes()).hexdigest(),start_min_y=m['setup']['all_particles_min_height'],near_table_fraction=m['setup']['near_table_fraction'],last_grasped_interval_velocity=m.get('last_grasped_interval_velocity'))
        records.append(record)
        image=Image.open(ep/m['frames'][-1]['path']).crop((0,30,960,510));buf=io.BytesIO();image.save(buf,format='PNG')
        colors=np.full((*shape,3),245,np.uint8);colors[target]=[110,170,230];colors[mask]=[235,155,70];colors[target&mask]=[70,180,120];projection=Image.fromarray(colors).resize((480,300));pbuf=io.BytesIO();projection.save(pbuf,format='PNG')
        cards.append('<article><h3>'+html.escape(r['material']+' / '+r['variant']+' / repeat '+str(r['repeat']))+'</h3><p>'+f"Coverage {metric['coverage']:.3f} · outside {metric['outside']:.3f} · IoU {metric['iou']:.3f}<br>Projected area/original {metric['projected_area_ratio']:.3f} · height p95–p5/width {metric['height_p95_p5']:.3f}"+'</p><img src="data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()+'"><p>Actual top/side renders</p><img style="max-width:480px" src="data:image/png;base64,'+base64.b64encode(pbuf.getvalue()).decode()+'"><p>Projected mesh union: green overlap, blue uncovered target, orange outside cloth.</p></article>')
    transfers=[];materials=sorted({r['material'] for r in records});actions=sorted({r['action'] for r in records});keys={(r['material'],r['action'],r['repeat']) for r in records}
    if keys=={(m,a,k) for m in materials for a in actions for k in (0,1)}:
        q={(r['material'],r['action'],r['repeat']):r['metrics']['iou'] for r in records}
        for c,e in ((0,1),(1,0)):
            shared=max(actions,key=lambda a:sum(q[m,a,c] for m in materials));picks={m:max(actions,key=lambda a:q[m,a,c]) for m in materials};gains={m:q[m,picks[m],e]-q[m,shared,e] for m in materials};transfers.append(dict(selection_repeat=c,evaluation_repeat=e,shared=shared,picks=picks,gains=gains,mean_gain=sum(gains.values())/len(materials)))
    result=dict(invalid_rows=[r for r in rows if not r['valid']], partial=args.allow_partial, note='No automatic usable labels. Projected area is not wrinkle-free certification; height includes benign curvature. IoU alone cannot establish success.',rows=records,repeat_transfer=transfers)
    (args.output/'placement-metrics.json').write_text(json.dumps(result,indent=2))
    warning = '<h2>PARTIAL RUN: '+str(len(records))+' valid episodes. Failed/absent episodes are not successes; full repeat comparison unavailable.</h2>' if args.allow_partial else ''
    header='<!doctype html><meta charset="utf-8"><title>Placement review</title><style>body{font:17px system-ui;margin:25px}main{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}article{border:1px solid #ccc;padding:15px}img{width:100%}pre{white-space:pre-wrap}</style><h1>Placement: shape and target placement</h1><p>'+result['note']+'</p><p>Actual top/side renders plus fixed-target triangle-union footprint. Distances remain simulator coordinates. Compare curls and bunching independently from coverage/overhang.</p>'
    (args.output/'placement-review.html').write_text(header+warning+'<main>'+''.join(cards)+'</main><h2>Repeat transfer (descriptive)</h2><pre>'+html.escape(json.dumps(transfers,indent=2))+'</pre>')
    print('Wrote',len(records),'cases to',args.output)

if __name__=='__main__':main()
