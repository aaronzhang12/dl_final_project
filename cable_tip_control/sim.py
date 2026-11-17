"""MuJoCo planar chain with clamped first link and physically actuated slide hand."""
import math
import numpy as np
import mujoco


def smooth(u):
    u=np.clip(u,0,1);return 10*u**3-15*u**4+6*u**5


def command(t, action, gain=1., kind='task'):
    if kind=='probe':
        points=[0,.06,-.06,0]
        if t>=.75:return 0.
        i=min(2,int(max(t,0)/.25));return float(points[i]+(points[i+1]-points[i])*smooth((t-i*.25)/.25))
    if kind=='decay':return 0.
    return float(.18*smooth(gain*t/.60)+action['A']*smooth(gain*(t-.30)/action['D']))


def actions():
    return [dict(id=f'A{a:.2f}-D{d:.2f}',A=a,D=d) for a in (.12,.22,.32) for d in (.25,.40,.55)]


def xml(cfg, stiffness, damping):
    n=cfg['links'];length=cfg['length']/n
    parts=[f'''<mujoco model="cable_tip"><compiler angle="radian"/>
    <option timestep="{cfg['dt']}" gravity="0 0 -9.81" integrator="implicitfast" iterations="50" tolerance="1e-10"/>
    <visual><headlight ambient=".5 .5 .5" diffuse=".8 .8 .8"/><global offwidth="{cfg['width']}" offheight="{cfg['height']}"/><rgba haze="1 1 1 1"/></visual>
    <default><geom contype="0" conaffinity="0" rgba=".20 .65 1 1"/>
    <joint type="hinge" axis="0 1 0" stiffness="{stiffness}" damping="{damping}" limited="false"/></default>
    <worldbody><light pos="0 -2 2" dir="0 1 -1" diffuse=".8 .8 .8"/>
    <camera name="side" pos=".35 -3 -.2" xyaxes="1 0 0 0 0 1" fovy="40"/>
    <body name="hand"><joint name="slide" type="slide" axis="1 0 0" stiffness="0" damping="0"/>
    <geom type="box" size=".025 .018 .018" mass=".20" rgba=".2 .55 .25 1"/>
    <site name="grip" pos="0 0 0" size=".002" rgba="0 0 0 0"/>''']
    for i in range(n):
        parts.append(f'<body name="link{i}" pos="0 0 {0 if i==0 else -length}">')
        if i>0:parts.append(f'<joint name="bend{i}"/>')
        parts.append(f'<geom type="cylinder" pos="0 0 {-length/2}" size="{cfg["diameter"]/2} {length/2}" mass="{cfg["mass"]/n}"/>')
        if i==n//2-1:parts.append(f'<site name="mid" pos="0 0 {-length}" size=".005" rgba="1 .8 0 1"/>')
        if i==n-1:parts.append(f'<site name="tip" pos="0 0 {-length}" size=".006" rgba="1 0 0 1"/>')
    parts.extend(['</body>']*n)
    parts.append('</body></worldbody><actuator><position name="hand_servo" joint="slide" kp="20000" kv="120"/></actuator></mujoco>')
    return ''.join(parts)


class Cable:
    def __init__(self,cfg,stiffness,damping,angle=0):
        self.cfg=cfg;self.xml=xml(cfg,stiffness,damping)
        self.model=mujoco.MjModel.from_xml_string(self.xml);self.data=mujoco.MjData(self.model)
        # Vertical zero pose is an exact equilibrium; small initial bending is a logged task-start perturbation.
        self.data.qpos[1]=angle
        mujoco.mj_forward(self.model,self.data)
        self.renderer=None

    def state(self):
        d=self.data
        return dict(t=float(d.time),tip=d.site('tip').xpos.copy().tolist(),mid=d.site('mid').xpos.copy().tolist(),
                    grip=d.site('grip').xpos.copy().tolist(),qpos=d.qpos.copy().tolist(),qvel=d.qvel.copy().tolist())

    def step(self,value,velocity=0.):
        self.data.ctrl[0]=value+(120/20000)*velocity;mujoco.mj_step(self.model,self.data)
        mujoco.mj_forward(self.model,self.data)
        if not np.isfinite(self.data.qpos).all() or any(w.number for w in self.data.warning):
            raise RuntimeError('Nonfinite state or MuJoCo warning')

    def rgb(self):
        if self.renderer is None:self.renderer=mujoco.Renderer(self.model,self.cfg['height'],self.cfg['width'])
        self.renderer.update_scene(self.data,camera='side');return self.renderer.render().copy()

    def close(self):
        if self.renderer is not None:self.renderer.close()
