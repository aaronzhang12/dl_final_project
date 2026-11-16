"""RGB-only tracking. No Bullet imports or state/segmentation inputs."""
import numpy as np


def track(rgb, span, center):
    rgb=rgb.astype(float)
    mask=(rgb[:,:,0]>1.7*rgb[:,:,1]) & (rgb[:,:,0]>1.7*rgb[:,:,2]) & (rgb[:,:,0]>50)
    y,x=np.where(mask)
    if len(x)<20:
        return dict(valid=False,reason='missing foreground')
    h,w=mask.shape; scale=span/w
    clipped=bool(x.min()==0 or x.max()==w-1 or y.min()==0 or y.max()==h-1)
    return dict(valid=not clipped,x=float(center[0]+(x.mean()-(w-1)/2)*scale),
                z=float(center[1]+((h-1)/2-y.mean())*scale),pixels=len(x),
                width=int(x.max()-x.min()+1),height=int(y.max()-y.min()+1),clipped=clipped)


def features(kind, frames):
    rows=[f for f in frames if f['track']['valid']]
    if len(rows)!=len(frames) or len(rows)<5:
        return dict(valid=False,reason='missing or clipped track')
    t=np.array([r['t'] for r in rows]); x=np.array([r['track']['x'] for r in rows]); z=np.array([r['track']['z'] for r in rows])
    if kind=='slide':
        moving=np.where(x<x[-1]-.004)[0]
        if len(moving)<5: return dict(valid=False,reason='too few moving frames')
        end=moving[-1]+1; co=np.polyfit(t[:end],x[:end],2)
        return dict(valid=True,deceleration=float(-2*co[0]),stop_distance=float(x[-1]-x[0]),
                    fit_window=[float(t[0]),float(t[end-1])],rmse=float(np.sqrt(np.mean((np.polyval(co,t[:end])-x[:end])**2))))
    # First local trough; a flat landing is explicitly unresolved at pixel scale.
    minima=np.where((z[1:-1]<=z[:-2])&(z[1:-1]<z[2:]))[0]+1
    minima=minima[t[minima]>.08]
    if not len(minima): return dict(valid=True,rebound_height=None,censored=True)
    i=int(minima[0]); end=min(len(z),i+int(.4/(t[1]-t[0])))
    rebound=float(max(z[i:end])-z[i]); censored=rebound<.005
    return dict(valid=True,rebound_height=None if censored else rebound,censored=censored,contact_time=float(t[i]))
