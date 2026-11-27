"""A shallow symmetric bend, using the existing named-joint timeline.

Recipe angles are mechanical-frame angles. No human anatomical claim. Hip and
ankle +X angles sum to the knee's -X bend, leaving each whole desired foot flat.
The translated reference root is solved from the initial foot frame positions;
the actual root remains unactuated and is never repositioned during a trial.
"""
from __future__ import annotations
import math
import joint_timeline as jt

DURATION_S=12.0
KNEE_DEG=30.0
ANCHORS=tuple(s+'_'+part for s in ('left','right') for part in ('ankle','hindfoot','forefoot','toe'))
SETTLED_WINDOW=(0.5,1.0)
HOLD_WINDOW=(4.0,6.0)
RECOVERY_WINDOW=(11.0,12.0)


def recipe():
    tracks={}
    for side in ('left','right'):
        for part,axis,peak in [('hip',[1.,0.,0.],15.),('knee',[-1.,0.,0.],30.),('ankle',[1.,0.,0.],15.)]:
            tracks[side+'_'+part]={
                'axis':axis,
                'knots':[[0.,0.],[1.,0.],[4.,peak],[6.,peak],[9.,0.],[12.,0.]],
                'active_window_s':[1.,9.],
                'holds':[{'window_s':[4.,6.],'angle_deg':peak}]}
    return jt.validate({'schema':jt.SCHEMA,'name':'shallow_two_foot_bend','duration_s':DURATION_S,'tracks':tracks})


def bind(rig,profile,mapping,pp,nq,neutral):
    return jt.BoundTimeline(rig,profile,mapping,pp,nq,neutral,recipe(),anchor_frames=ANCHORS)


def design_geometry(rig):
    """Derive, never duplicate, the leg dimensions from the canonical rig."""
    lengths={}
    for side in ('left','right'):
        hip,knee,ankle=(rig.joints[side+'_'+x] for x in ('hip','knee','ankle'))
        jt.require(hip.parent==rig.root and knee.parent==hip.name and ankle.parent==knee.name,'Leg hierarchy changed')
        for j in (knee,ankle):
            jt.require(abs(j.offset[0])<1e-12 and abs(j.offset[1])<1e-12 and j.offset[2]<0,'This shallow-bend recipe requires initially straight vertical leg links')
        lengths[side]=[-float(knee.offset[2]),-float(ankle.offset[2])]
    jt.require(lengths['left']==lengths['right'],'This recipe requires matching left/right leg geometry')
    thigh,shank=lengths['left'];h=math.radians(KNEE_DEG/2)
    # -Z links rotated +h and -h: cancel desired foot rotation, not link length.
    drop=(thigh+shank)*(1-math.cos(h))
    forward=(shank-thigh)*math.sin(h)
    return {'leg_lengths_m':lengths,'knee_bend_deg':KNEE_DEG,
            'hip_and_ankle_deg':KNEE_DEG/2,
            'ideal_pelvis_drop_m':drop,'ideal_pelvis_forward_shift_m':forward,
            'anchors':list(ANCHORS),
            'derivation':'hip=ankle=knee/2; foot net pitch is zero. Different thigh/shank lengths produce a small reference-root Y translation. One translation must satisfy all eight anchors.',
            'scope':'Desired kinematics, not measured support or a command to the physical root'}


def geometry(reference,geoms,upper,surface,policy):
    report=jt.geometry(reference,geoms,upper,surface,policy)
    design=design_geometry(reference.rig);neutral=reference.neutral()
    p0,q0=reference.rig.forward(neutral['local_rotations'],neutral['root_position'])
    vertices0={g['name']:reference.pp.proxy_world_points(g,p0,q0) for g in geoms if g['name'].startswith('sole_')}
    # Compare all sole material vertices, not whichever vertex is currently lowest.
    maximum_sole_motion=maximum_foot_rotation=maximum_formula_error=0.
    for i in range(round(DURATION_S*100)+1):
        t=i/100.;person=reference.person_at(t);xyz,q=reference.rig.forward(person['local_rotations'],person['root_position'])
        points={g['name']:reference.pp.proxy_world_points(g,xyz,q) for g in geoms if g['name'].startswith('sole_')}
        for name in vertices0:
            if name.startswith('sole_'):
                jt.require(len(points[name])==len(vertices0[name]),'Sole material coverage changed')
                maximum_sole_motion=max(maximum_sole_motion,*(math.dist(a,b) for a,b in zip(points[name],vertices0[name])))
        for side in ('left','right'):
            maximum_foot_rotation=max(maximum_foot_rotation,jt.rotation_distance_deg(q[side+'_ankle'],q0[side+'_ankle']))
        h=math.radians(jt.angle_at(recipe()['tracks']['left_hip']['knots'],t))
        thigh,shank=design['leg_lengths_m']['left']
        expected=[neutral['root_position'][0],neutral['root_position'][1]+(shank-thigh)*math.sin(h),
                  neutral['root_position'][2]-(thigh+shank)*(1-math.cos(h))]
        maximum_formula_error=max(maximum_formula_error,math.dist(expected,person['root_position']))
    jt.require(maximum_sole_motion<1e-9 and maximum_foot_rotation<1e-8 and maximum_formula_error<1e-9,'Desired support geometry is inconsistent')
    report.update({'design':design,'sole_material_vertex_drift_max_m':maximum_sole_motion,
        'foot_orientation_change_max_deg':maximum_foot_rotation,'analytical_root_discrepancy_max_m':maximum_formula_error,
        'root_translation_is_reference_only':True})
    return report
