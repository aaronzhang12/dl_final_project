import argparse,json,os,subprocess,sys,hashlib,shutil,re
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--plan',required=True);p.add_argument('--output',required=True);a=p.parse_args()
plan=json.loads(Path(a.plan).read_text());out=Path(a.output);out.mkdir();(out/'plan.json').write_text(json.dumps(plan,indent=2));rows=[]
root=Path(__file__).resolve().parents[2]
env=os.environ.copy();src=env.get('SOFTGYM_SOURCE_DIR',str(root/'cloth_transfer/external/softgym'));env['PYFLEXROOT']=src+'/PyFlex';env['PYTHONPATH']=src+':'+src+'/PyFlex/bindings/build:'+str(root/'cloth_transfer/src')+':'+env.get('PYTHONPATH','');env['LD_LIBRARY_PATH']=src+'/PyFlex/external/SDL2-2.0.4/lib/x64:'+env.get('LD_LIBRARY_PATH','')
if plan.get('start_source_job'):
 if not re.fullmatch(r'\d+',plan['start_source_job']):raise ValueError('Invalid source job')
 source=Path.home()/'scratch/cloth-transfer/runs'/('liquid-'+plan['start_source_job'])/'screen'
 for name,expected in plan['start_hashes'].items():
  if not re.fullmatch(r'start-v[0-9]+(?:\.[0-9]+)?-r[0-9]+\.npz',name):raise ValueError('Unsafe start name')
  if hashlib.sha256((source/name).read_bytes()).hexdigest()!=expected:raise ValueError('Historical start mismatch')
  shutil.copy2(str(source/name),str(out/name))
for i,case in enumerate(plan['cases']):
 config=dict(plan);config.pop('cases');config.update(case);name='e{:02d}-v{}-r{}-{}-h{}'.format(i,case['viscosity'],case['repeat'],case['kind'],case['hold']);name+='-a'+str(config['angle']);path=out/(name+'.json');path.write_text(json.dumps(config));start=out/('start-v{}-r{}.npz'.format(case['viscosity'],case['repeat']))
 with (out/(name+'.log')).open('w') as log:
  try:code=subprocess.run([sys.executable,str(root/'liquid_pouring/scripts/episode.py'),'--case',str(path),'--output',str(out/name),'--start',str(start)],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=180).returncode
  except subprocess.TimeoutExpired:code=124
 row=dict(case,episode=name,exit_code=code);rows.append(row);(out/'summary.json').write_text(json.dumps(rows,indent=2))
 if code:raise RuntimeError('Episode failed; inspect '+name)
