"""Build portable review of actual rendered frames and separate diagnostic traces."""
import argparse,csv,html,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();root=a.root
rows=json.loads((root/'summary.json').read_text());data=[]
for row in rows:
 path=root/row['episode']/'manifest.json'
 if path.exists():
  record=json.loads(path.read_text());data.append(dict(episode=row['episode'],record=record))
page='''<!doctype html><meta charset="utf-8"><title>Liquid pilot actual renders</title><style>body{font:16px system-ui;background:#eef1f5;margin:24px}section{background:white;padding:18px;margin:15px 0;display:inline-block;vertical-align:top;width:490px}img{width:480px}input{width:470px}pre{white-space:pre-wrap;font-size:12px}button{padding:8px}</style><h1>Liquid pilot: actual RGB and diagnostics</h1><p>RGB files contain no labels. Labels here are review UI only. All percentages use initial particle count. Repeats are reproducibility checks.</p><div id="cards"></div><script>const data=DATA;for(const item of data){const r=item.record;const s=document.createElement('section');s.innerHTML='<h3>'+item.episode+'</h3><img><br><button>Play / pause</button><input type="range"><p class="t"></p><pre></pre>';cards.append(s);const slider=s.querySelector('input');slider.min=0;slider.max=r.frames.length-1;slider.value=0;const show=()=>{const f=r.frames[+slider.value];s.querySelector('img').src=item.episode+'/'+f.path;s.querySelector('.t').textContent=f.phase+' | '+f.t.toFixed(2)+' s'};slider.oninput=show;let timer;s.querySelector('button').onclick=()=>{if(timer){clearInterval(timer);timer=null}else timer=setInterval(()=>{slider.value=(+slider.value+1)%r.frames.length;show()},34)};s.querySelector('pre').textContent=JSON.stringify({valid:r.valid,error:r.error,metrics:r.metrics,ever_exited:r.ever_exited_source,boundary:r.boundary_sensitivity,endpoint_range:r.endpoint_receiver_range_pp},null,2);show()}</script>'''
(root/'review.html').write_text(page.replace('DATA',json.dumps(data).replace('</','<\\/')))
flat=[]
for item in data:
 r=item['record'];c=r['case'];m=r.get('metrics',{});flat.append(dict(episode=item['episode'],viscosity=c['viscosity'],repeat=c['repeat'],kind=c['kind'],hold=c['hold'],valid=r['valid'],receiver=m.get('receiver'),outside=m.get('outside'),source=m.get('source'),signed_error=m.get('signed_error') if c['kind']=='pour' else None,absolute_error=m.get('absolute_error') if c['kind']=='pour' else None,afterflow=m.get('afterflow'),elapsed=m.get('elapsed'),endpoint_range=r.get('endpoint_receiver_range_pp'),error=r.get('error','')))
if flat:
 with (root/'metrics.csv').open('w') as f:
  writer=csv.DictWriter(f,fieldnames=list(flat[0]),lineterminator='\n');writer.writeheader();writer.writerows(flat)
print(json.dumps(flat,indent=2))
