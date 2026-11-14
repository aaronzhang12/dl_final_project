"""Audit original hanging laydown only. No simulator, remote access or submission."""
import base64,hashlib,html,io,json,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from footprint import topology,raster,scores

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'runs/campaigns/task-screen-v1'
OUT=ROOT/'runs/placement-v1-audit'


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def encoded(im):
    b=io.BytesIO();im.save(b,format='PNG');return base64.b64encode(b.getvalue()).decode()


def main():
    OUT.mkdir(exist_ok=True)
    ledger=json.loads((SOURCE/'ledger.json').read_text());episodes=[];metadata=[]
    for entry in ledger['batches']:
        if entry['batch'] not in ('screen_a','repeat_a'):continue
        screen=SOURCE/'roots'/entry['token']/'screen'
        for row in json.loads((screen/'summary.json').read_text()):
            if row['task']!='hanging_laydown':continue
            ep=screen/row['episode'];record=json.loads((ep/'manifest.json').read_text());g=dict(np.load(ep/'geometry.npz'))
            if not row['valid'] or not record['valid'] or not record['released']:raise ValueError('Invalid trial')
            if any(x['expected']!=x['actual'] for x in record['grasps']):raise ValueError('Grasp mismatch')
            commands=record['commands'];motion=[c for c in commands if c['phase']=='motion'];release=next(c for c in commands if c['phase']=='release')
            pre=[c for c in commands if c['phase'].startswith('setup') or c['phase']=='initial_grasp']
            last=np.array(motion[-1]['targets']);prior=np.array(motion[-2]['targets'])
            item=dict(material=row['material'],action=row['variant'],repeat=row['repeat'],job=entry['job_id'],commit=entry['commit'],
                stiffness=record['task_config']['stiffness'],reset_seed=record['settings']['seed'],
                manifest=str(ep/'manifest.json'),manifest_sha256=digest(ep/'manifest.json'),geometry_sha256=digest(ep/'geometry.npz'),
                source_sha=record['softgym_commit'],binary_sha=record['pyflex_binary_sha256'],container_sha=(screen.parent/'container.sha256').read_text().split()[0],
                config=record['task_config'],grasps=record['grasps'],setup=record['setup'],
                initial_min_y=float(g['task_initial'][:,1].min()),near_table_fraction=float(np.mean(g['task_initial'][:,1]<=.015)),
                release_time=record['release_time'],task_start_time=record['task_start_time'],settle_seconds=record['frames'][-1]['time']-record['release_time'],
                release_command=release,nominal_last_interval_velocity=((last-prior)/.01).tolist(),
                actual_picker_pose_and_velocity='Not independently recorded; target commands only. Cannot claim measured picker velocity.',
                motion_command_sha256=hashlib.sha256(json.dumps(motion,sort_keys=True).encode()).hexdigest(),
                final_frame=str(ep/record['frames'][-1]['path']),final_rms_speed=record['metrics']['final_rms_speed'])
            episodes.append((item,record,g,pre));metadata.append(item)
    if len(episodes)!=32:raise ValueError('Expected 4 materials x 4 original actions x 2 repeats')
    canonical=episodes[0][2]['canonical'];tri=topology(48,32)
    for item,rec,g,pre in episodes:
        if not np.array_equal(g['canonical'],canonical):raise ValueError('Targets differ')
    target_bounds=[canonical[:,[0,2]].min(axis=0),canonical[:,[0,2]].max(axis=0)]
    # Shared bounds, origin, resolution across every episode and target.
    allpoints=np.concatenate([canonical[:,[0,2]]]+[g['final'][:,[0,2]] for _,_,g,_ in episodes])
    width=np.ptp(canonical[:,0]);rasters={}
    for resolution in (256,512):
        spacing=width/resolution;origin=np.floor(allpoints.min(axis=0)/spacing-2)*spacing
        size=np.ceil((allpoints.max(axis=0)-origin)/spacing+2).astype(int);shape=(int(size[1]),int(size[0]))
        corners=np.array([target_bounds[0],[target_bounds[1][0],target_bounds[0][1]],[target_bounds[0][0],target_bounds[1][1]],target_bounds[1]])
        target=raster(corners,topology(2,2),origin,shape,spacing)
        for item,rec,g,pre in episodes:
            mask=raster(g['final'][:,[0,2]],tri,origin,shape,spacing)
            item['footprint_'+str(resolution)]=scores(mask,target)
            if resolution==512:rasters[item['material'],item['action'],item['repeat']]=(mask,target,origin,spacing)
    comparisons=[]
    for m in sorted({i['material'] for i in metadata}):
        for rep in (0,1):
            group=[e for e in episodes if e[0]['material']==m and e[0]['repeat']==rep];base=next(e for e in group if e[0]['action']=='slow')
            for e in group:
                comparisons.append(dict(material=m,repeat=rep,action=e[0]['action'],
                    setup_commands_identical=e[3]==base[3],settings_identical=e[1]['settings']==base[1]['settings'],
                    initial_max_difference=float(np.max(np.abs(e[2]['initial']-base[2]['initial']))),
                    task_initial_max_difference=float(np.max(np.abs(e[2]['task_initial']-base[2]['task_initial'])))))
    transfers={}
    for name,actions in [('direct_raised',['slow','high_release']),('all_historical',['slow','fast','sweep','high_release'])]:
        q={(i['material'],i['action'],i['repeat']):i['footprint_512']['iou'] for i in metadata};materials=sorted({i['material'] for i in metadata});result=[]
        for choose,evaluate in ((0,1),(1,0)):
            shared=max(actions,key=lambda a:sum(q[m,a,choose] for m in materials))
            picks={m:max(actions,key=lambda a:q[m,a,choose]) for m in materials}
            gains={m:q[m,picks[m],evaluate]-q[m,shared,evaluate] for m in materials}
            result.append(dict(selection_repeat=choose,evaluation_repeat=evaluate,shared=shared,picks=picks,gains=gains,
                shared_mean=sum(q[m,shared,evaluate] for m in materials)/4,selected_mean=sum(q[m,picks[m],evaluate] for m in materials)/4,mean_gain=sum(gains.values())/4))
        transfers[name]=result
    report=dict(task='hanging_laydown only',target_bounds_xz=np.asarray(target_bounds).tolist(),topology='Pinned PyFlex CreateSpringGrid: (a,b,c),(a,c,d); winding flips do not alter projected union',
        raster='cell-center triangle union; no particle dilation, no layer double count; width/256 and width/512',episodes=metadata,start_comparisons=comparisons,repeat_transfer_descriptive_only=transfers)
    (OUT/'audit.json').write_text(json.dumps(report,indent=2))
    parts=['<!doctype html><meta charset="utf-8"><title>Placement v1 historical audit</title><style>body{font:16px system-ui;margin:25px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #aaa;padding:8px;vertical-align:top}td{width:23%}img{max-width:100%}.warning{background:#fff0ce;padding:15px}</style><h1>Placement v1: historical hanging-laydown audit</h1><p class="warning">Historical .35-height starts may already touch the table. Repeats are reproducibility checks, not independent randomized starting cloth states. Actual recordings are oblique views only. Diagrams below are saved-geometry projections, NOT new simulator renders. No training or new simulation.</p><p>Fixed target = canonical flat rectangle. C = target coverage; O = outside-target fraction of cloth footprint; IoU = projected triangle-union overlap. Orange footprint, blue target, green overlap. Side geometry is a wire mesh, not a physical render.</p>']
    for rep in (0,1):
        parts.append('<h2>Repeat '+str(rep)+'</h2><table><tr><th>Material</th>'+''.join('<th>'+a+'</th>' for a in ('slow','high_release','fast','sweep'))+'</tr>')
        for m in sorted({i['material'] for i in metadata}):
            parts.append('<tr><th>'+m+'</th>')
            for a in ('slow','high_release','fast','sweep'):
                item,rec,g,pre=next(e for e in episodes if e[0]['material']==m and e[0]['action']==a)
                raw=Image.open(item['final_frame']).convert('RGB'); mask,target,origin,spacing=rasters[m,a,rep]
                pix=np.full((*mask.shape,3),245,dtype=np.uint8);pix[target]=[120,180,240];pix[mask]=[240,150,70];pix[target&mask]=[70,180,120]
                projection=Image.fromarray(pix).resize((480,300));canvas=Image.new('RGB',(480,960),'white');canvas.paste(raw.resize((480,480)),(0,0));canvas.paste(projection,(0,500))
                draw=ImageDraw.Draw(canvas);draw.text((8,483),'TOP FOOTPRINT (geometry raster)',fill='black');draw.text((8,812),'SIDE X/Y WIREFRAME (geometry)',fill='black')
                point=lambda v:(float(240+v[0]*1000),float(945-v[1]*1000))
                grid=g['final'].reshape(32,48,3)
                for line in list(grid[::4])+[grid[:,k] for k in range(0,48,4)]:draw.line([point(v) for v in line],fill='#777777',width=1)
                draw.line([point([target_bounds[0][0],.005,0]),point([target_bounds[1][0],.005,0])],fill='blue',width=2)
                dest=OUT/f'{m}-{a}-r{rep}.png';canvas.save(dest)
                v=item['footprint_512'];parts.append('<td>'+f"C {v['coverage']:.3f} · O {v['outside']:.3f} · IoU {v['iou']:.3f}<br>Start min y {item['initial_min_y']:.4f}; near-table {item['near_table_fraction']:.1%}<br>"+'<img src="data:image/png;base64,'+encoded(canvas)+'"></td>')
            parts.append('</tr>')
        parts.append('</table>')
    parts.append('<h2>Descriptive repeat transfer (setup caveats apply)</h2><pre>'+html.escape(json.dumps(transfers,indent=2))+'</pre>')
    (OUT/'index.html').write_text('\n'.join(parts))
    print(json.dumps(transfers,indent=2));print('max raster delta',max(abs(i['footprint_512']['iou']-i['footprint_256']['iou']) for i in metadata))
    print('start comparisons max',max(c['task_initial_max_difference'] for c in comparisons))
    for i in metadata:
        if i['action'] in ('slow','high_release'):print(i['material'],i['action'],i['repeat'],i['initial_min_y'],i['near_table_fraction'],i['footprint_512'])

if __name__=='__main__':main()
