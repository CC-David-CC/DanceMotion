"""Foot poses placed by their rendered surfaces; prescribed kinematics only."""
import math
from surface_geometry import body_capsules, evaluate_surface

def qx(degrees):
    half=math.radians(degrees)/2
    return (math.cos(half),math.sin(half),0.,0.)

def generate_foot_state(rig,ankle_degrees,mtp_degrees,ground_gap=0.0):
    if not all(math.isfinite(v) for v in (ankle_degrees,mtp_degrees,ground_gap)):
        raise ValueError('Angles and clearance must be finite')
    if ground_gap<0: raise ValueError('ground_gap must be nonnegative')
    rotations={}
    for side in ('left','right'):
        rotations[f'{side}_ankle']=qx(ankle_degrees)
        rotations[f'{side}_mtp']=qx(mtp_degrees)
    capsules=body_capsules(rig)
    positions,orientations=rig.forward(rotations=rotations,root_position=(0,0,1))
    surface=evaluate_surface(positions,orientations,capsules)
    root=(0.,0.,1-surface['minimum_clearance']+ground_gap)
    positions,orientations=rig.forward(rotations=rotations,root_position=root)
    surface=evaluate_surface(positions,orientations,capsules)
    if abs(surface['minimum_clearance']-ground_gap)>1e-8:
        raise RuntimeError('Surface alignment invariant failed')
    return {'root_position':root,'local_rotations':rotations,
            'positions':positions,'orientations':orientations,'surface':surface}
