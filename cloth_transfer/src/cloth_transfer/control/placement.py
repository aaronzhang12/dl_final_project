"""Frozen direct and moving-release placement paths; legacy Python compatible."""
from cloth_transfer.control.trajectory import sample_trajectory


def placement_variants():
    return [dict(task="hanging_laydown", variant=family+"_"+level, duration=2.,
                 arc=0., forward=0., release_height=h, hang_height=.42,
                 disturbance=.035, settle_seconds=1.5, top_camera_height=.9,
                 placement_height_smoke=True, placement_family=family,
                 backstroke_width_fraction=.25, backstroke_seconds=.4,
                 forward_seconds=1.6, release_velocity_x=-.20)
            for family in ("direct","sweep") for level,h in (("low",0.),("mid",.04),("high",.08))]


def placement_path(starts, ends, case, width):
    if case['placement_family']=='direct':
        return sample_trajectory(starts,ends,dict(duration=2.,offset1=[0,0,0],offset2=[0,0,0],timing_bias=0))[1:]
    if case['placement_family']!='sweep':raise ValueError('Unknown placement family')
    back=[[v[0]+case['backstroke_width_fraction']*width,v[1],v[2]] for v in starts]
    path=sample_trajectory(starts,back,dict(duration=case['backstroke_seconds'],offset1=[0,0,0],offset2=[0,0,0],timing_bias=0))[1:]
    duration=case['forward_seconds'];steps=int(round(duration/.01))
    # Cubic Hermite: zero velocity at backstroke reversal; forward endpoint
    # velocity remains nonzero in x, zero in y/z. No pre-release hold.
    for step in range(1,steps+1):
        t=step/steps; h0=2*t**3-3*t**2+1;h1=-2*t**3+3*t**2;hv=t**3-t**2
        path.append([[h0*s[k]+h1*e[k]+hv*duration*(case['release_velocity_x'] if k==0 else 0.)
                      for k in range(3)] for s,e in zip(back,ends)])
    return path
