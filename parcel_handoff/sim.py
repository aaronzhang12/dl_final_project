"""Explicit-step Bullet scene. Geometry/contacts are diagnostic, never RGB inputs."""
import itertools
import math
import numpy as np
import pybullet as p


def actions(g=9.81):
    result = []
    for angle in (0, 10, 20):
        theta = math.radians(angle)
        for x in (.47, .63, .75, .87, 1.03):
            t = math.sqrt(2 * (.27 + x * math.tan(theta)) / g)
            speed = x / (math.cos(theta) * t)
            result.append(dict(id=f'a{angle}-x{x:.2f}', angle=angle, speed=speed,
                               velocity=[speed * math.cos(theta), 0, speed * math.sin(theta)]))
    return result


def corners(position, quaternion, dimensions):
    rotation = np.asarray(p.getMatrixFromQuaternion(quaternion)).reshape(3, 3)
    local = np.array(list(itertools.product(*[(-v/2, v/2) for v in dimensions])))
    return local @ rotation.T + position


class Scene:
    def __init__(self, cfg, friction, restitution, kind):
        self.cfg, self.kind = cfg, kind
        self.client = p.connect(p.DIRECT)
        p.resetSimulation()
        p.setGravity(0, 0, -cfg['gravity'])
        p.setTimeStep(cfg['dt'])
        p.setPhysicsEngineParameter(numSolverIterations=cfg['solver_iterations'],
                                   restitutionVelocityThreshold=cfg['restitution_velocity_threshold'],
                                   deterministicOverlappingPairs=1)
        self.names = {}
        if kind in ('slide', 'drop'):
            self.floor = self.box([1.5, .5, .025], [.4, 0, -.025], 'coupon')
        else:
            self.floor = self.box([.2, .15, .025], [.75, 0, -.025], 'tray_floor')
            h = cfg['rim_height'] / 2
            for half, pos, name in [([.01,.17,h],[.54,0,h],'near_rim'),
                                    ([.01,.17,h],[.96,0,h],'far_rim'),
                                    ([.2,.01,h],[.75,-.16,h],'left_rim'),
                                    ([.2,.01,h],[.75,.16,h],'right_rim')]:
                self.box(half, pos, name)
            self.box([3, 2, .05], [.5, 0, -.55], 'catch_floor')
        self.parcel = self.box(np.array(cfg['dimensions'])/2, [0,0,.3], 'parcel', cfg['mass'])
        d = cfg['dimensions']; m = cfg['mass']
        inertia = [m*(d[1]**2+d[2]**2)/12, m*(d[0]**2+d[2]**2)/12, m*(d[0]**2+d[1]**2)/12]
        p.changeDynamics(self.parcel, -1, lateralFriction=friction, restitution=restitution,
                         linearDamping=0, angularDamping=0, rollingFriction=0, spinningFriction=0,
                         localInertiaDiagonal=inertia)
        self.contact = dict(parcel=dict(friction=friction,restitution=restitution,inertia=inertia),
                            floor_and_walls=cfg['liner'], rollingFriction=0, spinningFriction=0)
        # Orthographic side view: +x is image-right and +z image-up.
        self.center = (.4, .18) if kind in ('slide','drop') else (.65, .20)
        self.span = 1.2 if kind in ('slide','drop') else 1.8
        camera = cfg.get('probe_cameras', {}).get(kind, {})
        self.center = camera.get('center', self.center)
        self.span = camera.get('span', self.span)
        cx, cz = self.center
        self.view = p.computeViewMatrix([cx,-3,cz],[cx,0,cz],[0,0,1])
        aspect = cfg['width']/cfg['height']; sx=self.span; sz=sx/aspect
        near,far=2.5,3.5
        self.projection=[2/sx,0,0,0, 0,2/sz,0,0, 0,0,-2/(far-near),0, 0,0,-(far+near)/(far-near),1]

    def box(self, half, pos, name, mass=0):
        col=p.createCollisionShape(p.GEOM_BOX,halfExtents=list(half))
        color=[.85,.12,.08,1] if mass else [.55,.60,.65,1]
        vis=p.createVisualShape(p.GEOM_BOX,halfExtents=list(half),rgbaColor=color)
        body=p.createMultiBody(mass,col,vis,pos)
        self.names[body]=name
        p.changeDynamics(body,-1,**self.cfg['liner'],rollingFriction=0,spinningFriction=0)
        return body

    def reset(self, position, velocity, yaw=0):
        p.resetBasePositionAndOrientation(self.parcel,position,p.getQuaternionFromEuler([0,0,yaw]))
        p.resetBaseVelocity(self.parcel,velocity,[0,0,0])

    def state(self, t):
        pos,q=p.getBasePositionAndOrientation(self.parcel)
        v,w=p.getBaseVelocity(self.parcel)
        contacts=p.getContactPoints(bodyA=self.parcel)
        bodies=sorted(set(self.names[c[2]] for c in contacts))
        pts=corners(pos,q,self.cfg['dimensions']); a,b,c,d=self.cfg['tray']; e=self.cfg['containment_tolerance']
        contained=bool(np.all((pts[:,0]>=a-e)&(pts[:,0]<=b+e)&(pts[:,1]>=c-e)&(pts[:,1]<=d+e)))
        support=any(c[2]==self.floor and c[7][2]>.8 and c[9]>0 for c in contacts)
        quiet=np.linalg.norm(v)<self.cfg['linear_tolerance'] and np.linalg.norm(w)<self.cfg['angular_tolerance']
        return dict(t=t,position=pos,quaternion=q,velocity=v,angular_velocity=w,contacts=bodies,
                    contained=contained,supported=bool(support),settled=bool(contained and support and quiet))

    def rgb(self):
        c=self.cfg
        rgba=p.getCameraImage(c['width'],c['height'],self.view,self.projection,
                              renderer=p.ER_TINY_RENDERER,flags=p.ER_NO_SEGMENTATION_MASK)[2]
        return np.asarray(rgba,dtype=np.uint8).reshape(c['height'],c['width'],4)[:,:,:3]

    def top_rgb(self):
        c=self.cfg
        view=p.computeViewMatrix([.75,0,3],[.75,0,0],[0,1,0])
        span=.9; vertical=span*c['height']/c['width']
        projection=[2/span,0,0,0, 0,2/vertical,0,0, 0,0,-2,0, 0,0,-6,1]
        rgba=p.getCameraImage(c['width'],c['height'],view,projection,
            renderer=p.ER_TINY_RENDERER,flags=p.ER_NO_SEGMENTATION_MASK)[2]
        return np.asarray(rgba,dtype=np.uint8).reshape(c['height'],c['width'],4)[:,:,:3]

    def close(self):
        p.disconnect(self.client)
