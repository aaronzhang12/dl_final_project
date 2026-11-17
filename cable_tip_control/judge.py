"""Continuous segment distance, with exact clipping to the eligible time window."""
import numpy as np


def score(times, tip, target, window=(.30,1.30), radii=(.025,.05,.075)):
    times=np.asarray(times,float);tip=np.asarray(tip,float);target=np.asarray(target,float)
    if len(times)<2 or tip.shape!=(len(times),len(target)) or np.any(np.diff(times)<=0):
        raise ValueError('Strictly increasing timestamps and matching tip coordinates required')
    if not np.isfinite(tip).all() or not np.isfinite(times).all():raise ValueError('Nonfinite trajectory')
    lo,hi=window;best=float('inf');closest=None;entries={r:None for r in radii}
    for i in range(len(times)-1):
        a=max(lo,times[i]);b=min(hi,times[i+1])
        if a>b:continue
        v=(tip[i+1]-tip[i])/(times[i+1]-times[i]);p=tip[i]+v*(a-times[i]);q=tip[i]+v*(b-times[i])
        delta=q-p;den=float(delta@delta);u=float(np.clip((target-p)@delta/den,0,1)) if den>0 else 0.
        distance=float(np.linalg.norm(p+u*delta-target))
        if distance<best:best=distance;closest=float(a+u*(b-a))
        for radius in radii:
            if entries[radius] is not None:continue
            w=p-target;c=float(w@w-radius**2)
            if c<=1e-14:entries[radius]=float(a);continue
            if den==0:continue
            bb=float(2*w@delta);disc=bb*bb-4*den*c
            if disc>=-1e-14:
                root=(-bb-np.sqrt(max(disc,0)))/(2*den)
                if -1e-12<=root<=1+1e-12:entries[radius]=float(a+np.clip(root,0,1)*(b-a))
    if closest is None:raise ValueError('No eligible trace segment')
    return dict(distance_cm=100*best,closest_time=closest,
        hits={str(r):bool(best<=r+1e-12) for r in radii},first_entry={str(r):entries[r] for r in radii})
