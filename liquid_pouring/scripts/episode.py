"""Pinned SoftGym liquid episode; Python 3.6 compatible, no learned inputs."""
import argparse, copy, hashlib, json, math, os, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'cloth_transfer/scripts'))
from sim_demo import verify_source

def main():
 p=argparse.ArgumentParser();p.add_argument('--case',required=True);p.add_argument('--output',required=True);p.add_argument('--start',required=True);a=p.parse_args()
 cfg=json.loads(Path(a.case).read_text());out=Path(a.output);out.mkdir();(out/'frames').mkdir()
 provenance=verify_source()
 import numpy as np
 import pyflex
 from PIL import Image
 from softgym.envs.pour_water import PourWaterPosControlEnv
 class FixedPour(PourWaterPosControlEnv):
  def get_cached_configs_and_states(self,*args): return [],[]
  def initialize_camera(self):
   self.camera_params={'default_camera':dict(pos=np.array(cfg.get('camera_position',[.14,.90,1.25])),angle=np.array(cfg.get('camera_angle',[0.,-.35,0.])),width=480,height=480)}
 env=FixedPour(observation_mode='cam_rgb',action_mode='rotation_bottom',headless=True,render=True,render_mode='fluid',camera_width=480,camera_height=480,action_repeat=1,use_cached_states=False,save_cached_states=False)
 config=env.get_default_config();config['fluid']['viscosity']=cfg['viscosity'];config['glass'].update(height=.22,glass_distance=.28,poured_height=.22)
 env.set_scene(copy.deepcopy(config),create_only=True);env.inner_step=0
 start=Path(a.start)
 fields=('particle_pos','particle_vel','shape_pos','glass_states','poured_glass_states')
 if start.exists():
  saved=np.load(str(start),allow_pickle=False);state={k:saved[k] for k in fields}
  env.glass_x,env.glass_y,env.glass_rotation=saved['pose'].tolist()
 else:
  # Fixed initialization, no environment randomization or viscosity-specific fill.
  source_y=cfg.get('source_y',.30)
  env.glass_x,env.glass_y,env.glass_rotation=0.,source_y,0.
  env.glass_states=env.rotate_glass(env.glass_states,0.,source_y,0.)
  env.glass_states[:,3:6]=env.glass_states[:,:3];env.glass_states[:,10:]=env.glass_states[:,6:10]
  env.set_shape_states(env.glass_states,env.poured_glass_states)
  spacing=.033*.55
  pos=np.ones((8*18*8,4));pos[:,:3]=np.array([[ (x-3.5)*spacing,source_y+.045+y*spacing*.5,(z-3.5)*spacing] for x in range(8) for y in range(18) for z in range(8)])
  assert len(pos)==pyflex.get_n_particles()
  pyflex.set_positions(pos);pyflex.set_velocities(np.zeros((len(pos),3)))
  for _ in range(500):env._step(np.zeros(3))
  state=copy.deepcopy(env.get_state());np.savez_compressed(str(start),pose=[env.glass_x,env.glass_y,env.glass_rotation],**{k:state[k] for k in fields})
 # Do not invoke stock set_state: it advances five undocumented reset steps.
 pyflex.set_positions(state['particle_pos']);pyflex.set_velocities(state['particle_vel']);pyflex.set_shape_states(state['shape_pos'])
 env.glass_states=state['glass_states'].copy();env.poured_glass_states=state['poured_glass_states'].copy()
 reset_error=float(np.max(np.abs(pyflex.get_positions()-state['particle_pos'])))
 record=dict(case=cfg,config=config,source=provenance,start_sha256=hashlib.sha256(start.read_bytes()).hexdigest(),reset_error=reset_error,frames=[],trace=[],commands=[],valid=False,repeats='deterministic initialization; reproducibility checks',dt=.01,camera={k:(v.tolist() if hasattr(v,'tolist') else v) for k,v in env.camera_params['default_camera'].items()})
 record['diagnostic_frames']=[]
 primary_camera=copy.deepcopy(env.camera_params['default_camera'])
 for view in cfg.get('diagnostic_views',{}):(out/('diagnostic_'+view)).mkdir()
 history=[];shapes=[];step=0;ever_exit=np.zeros(pyflex.get_n_particles(),dtype=bool);return_dose=None
 def membership(pos,source=True,margin=0):
  states=env.glass_states if source else env.poured_glass_states
  theta=env.glass_rotation if source else 0.
  rel=pos[:,:3]-states[0,:3];c,s=math.cos(theta),math.sin(theta)
  local=rel.copy();local[:,0]=c*rel[:,0]-s*rel[:,1];local[:,1]=s*rel[:,0]+c*rel[:,1]
  dx=env.glass_dis_x if source else env.poured_glass_dis_x;dz=env.glass_dis_z if source else env.poured_glass_dis_z;b=env.border if source else env.poured_border;h=env.height if source else env.poured_height
  mask=(abs(local[:,0])<=dx/2+margin)&(abs(local[:,2])<=dz/2+margin)&(local[:,1]>=b/2-margin)&(local[:,1]<=h+margin)
  return mask,local
 def observe(phase,capture=False):
  pos=pyflex.get_positions().reshape(-1,4);src,local=membership(pos);rec,_=membership(pos,False)
  if np.any(src&rec):raise ValueError('Overlapping interior masks')
  if not np.isfinite(pos).all():raise ValueError('Nonfinite particles')
  ever_exit[:]|=~src
  n=len(pos);counts=[int(src.sum()),int(rec.sum()),int((~(src|rec)).sum())]
  row=dict(t=round(step*.01,6),phase=phase,source=100*counts[0]/n,receiver=100*counts[1]/n,outside=100*counts[2]/n,counts=counts,pose=[env.glass_x,env.glass_y,env.glass_rotation])
  record['trace'].append(row);history.append(pos[:,:3].copy());shapes.append(pyflex.get_shape_states().reshape(-1,14).copy())
  if capture:
   path='frames/{:05d}.png'.format(step);Image.fromarray(env.get_image(480,480)).save(str(out/path));record['frames'].append(dict(path=path,t=row['t'],phase=phase))
   saved_render_state=(pyflex.get_positions().copy(),pyflex.get_velocities().copy(),pyflex.get_shape_states().copy())
   for view,camera in cfg.get('diagnostic_views',{}).items():
    env.update_camera('default_camera',camera)
    diagnostic_path='diagnostic_{}/{:05d}.png'.format(view,step)
    Image.fromarray(env.get_image(480,480)).save(str(out/diagnostic_path))
    record['diagnostic_frames'].append(dict(view=view,path=diagnostic_path,t=row['t'],phase=phase))
   if cfg.get('diagnostic_views'):env.update_camera('default_camera',primary_camera)
   for before,after in zip(saved_render_state,(pyflex.get_positions(),pyflex.get_velocities(),pyflex.get_shape_states())):
    if not np.array_equal(before,after):raise ValueError('Diagnostic rendering changed simulation state')
  return row
 def run(targets,phase):
  nonlocal step
  for target in targets:
   before=[env.glass_x,env.glass_y,env.glass_rotation];command=np.array([0.,0.,target-before[2]])
   if abs(command[2])>.015+1e-9:raise ValueError('Rotation ramp exceeds controller limit')
   env._step(command);step+=1
   record['commands'].append(dict(t=step*.01,command=command.tolist(),actual=[env.glass_x,env.glass_y,env.glass_rotation]))
   if abs(env.glass_rotation-target)>1e-6:raise ValueError('Rejected cup motion/collision')
   current=observe(phase,step in capture_steps)
   if cfg['kind']=='feedback' and phase in ('tilt','hold') and current['receiver']>=cfg['cutoff']:
    record['feedback_trigger']=dict(t=step*.01,receiver=current['receiver'],angle=env.glass_rotation,cutoff=cfg['cutoff'])
    return True
  return False
 def hold(seconds,angle,phase):return run([angle]*int(round(seconds*100)),phase)
 def ramp(start,end,seconds,phase):
  n=int(round(seconds*100));return run([start+(end-start)*(3*(i/n)**2-2*(i/n)**3) for i in range(1,n+1)],phase)
 fps=30 if cfg['kind']=='probe' else cfg.get('pour_fps',30)
 capture_steps=set(int(round(i*100/fps)) for i in range(int(40*fps)))
 record['capture_fps']=fps
 try:
  initial=observe('initial',True)
  if initial['source']!=100:raise ValueError('Initial fill not fully inside source')
  if reset_error>1e-6:raise ValueError('Reset mismatch')
  if cfg['kind']=='probe':
   angle=math.radians(cfg['probe_angle']);hold(.25,0,'upright');ramp(0,angle,cfg['probe_ramp'],'tilt');observe('peak',True);hold(.25,angle,'hold');ramp(angle,0,cfg['probe_ramp'],'return');hold(1.5,0,'recovery')
   record['ever_exited_source']=int(ever_exit.sum())
   if ever_exit.any():raise ValueError('Nonpouring probe emitted particles')
  elif cfg['kind']=='feedback':
   angle=math.radians(cfg['angle']);triggered=ramp(0,angle,cfg['ramp'],'tilt')
   if not triggered:triggered=hold(cfg['hold'],angle,'hold')
   record['feedback_reached_cutoff']=bool(triggered);return_dose=record['trace'][-1]['receiver'];ramp(env.glass_rotation,0,cfg['ramp'],'return');hold(cfg['settle'],0,'settle')
  else:
   angle=math.radians(cfg['angle']);ramp(0,angle,cfg['ramp'],'tilt');hold(cfg['hold'],angle,'hold');return_dose=record['trace'][-1]['receiver'];ramp(angle,0,cfg['ramp'],'return');hold(cfg['settle'],0,'settle')
  final=observe('final',True);record['metrics']=dict(final,absolute_error=abs(final['receiver']-50),signed_error=final['receiver']-50,afterflow=None if return_dose is None else final['receiver']-return_dose,elapsed=step*.01)
  record['boundary_sensitivity']={}
  pos=pyflex.get_positions().reshape(-1,4)
  for margin in (-.0033,-.001,0,.001,.0033):
   s,_=membership(pos,True,margin);r,_=membership(pos,False,margin);record['boundary_sensitivity'][str(margin)]=dict(receiver=100*float(r.mean()),outside=100*float((~(s|r)).mean()))
  tail=[r['receiver'] for r in record['trace'] if r['t']>=step*.01-.5];record['endpoint_receiver_range_pp']=max(tail)-min(tail)
  record['valid']=True
 except Exception as e:
  record['error']=repr(e)
 finally:
  np.savez_compressed(str(out/'geometry.npz'),positions=np.array(history),shapes=np.array(shapes))
  (out/'manifest.json').write_text(json.dumps(record,indent=2,allow_nan=False));pyflex.clean()
 if not record['valid']:raise RuntimeError(record.get('error'))
if __name__=='__main__':main()
