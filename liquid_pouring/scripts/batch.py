import argparse,json,os,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--plan',required=True);p.add_argument('--output',required=True);a=p.parse_args()
plan=json.loads(Path(a.plan).read_text());out=Path(a.output);out.mkdir();(out/'plan.json').write_text(json.dumps(plan,indent=2));rows=[]
root=Path(__file__).resolve().parents[2]
env=os.environ.copy();src=env.get('SOFTGYM_SOURCE_DIR',str(root/'cloth_transfer/external/softgym'));env['PYFLEXROOT']=src+'/PyFlex';env['PYTHONPATH']=src+':'+src+'/PyFlex/bindings/build:'+str(root/'cloth_transfer/src')+':'+env.get('PYTHONPATH','');env['LD_LIBRARY_PATH']=src+'/PyFlex/external/SDL2-2.0.4/lib/x64:'+env.get('LD_LIBRARY_PATH','')
for i,case in enumerate(plan['cases']):
 config=dict(plan);config.pop('cases');config.update(case);name='e{:02d}-v{}-r{}-{}-h{}'.format(i,case['viscosity'],case['repeat'],case['kind'],case['hold']);path=out/(name+'.json');path.write_text(json.dumps(config));start=out/('start-v{}-r{}.npz'.format(case['viscosity'],case['repeat']))
 with (out/(name+'.log')).open('w') as log:
  try:code=subprocess.run([sys.executable,str(root/'liquid_pouring/scripts/episode.py'),'--case',str(path),'--output',str(out/name),'--start',str(start)],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=180).returncode
  except subprocess.TimeoutExpired:code=124
 row=dict(case,episode=name,exit_code=code);rows.append(row);(out/'summary.json').write_text(json.dumps(rows,indent=2))
 if code:raise RuntimeError('Episode failed; inspect '+name)
