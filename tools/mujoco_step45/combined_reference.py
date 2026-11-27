"""Compose disjoint, already-qualified named tracks. Targets, never body state.

One writer per joint. No clip blending, retiming, interpolation of recordings,
new controller, or phase-dependent state reset. Right-leading is the genuine
geometric mirror: swap arm starts AND reverse spine signs.
"""
from __future__ import annotations
import copy
from joint_timeline import require, validate, arm_recipe, torso_recipe, SCHEMA


def compose(name, *plans):
    require(isinstance(name,str) and name and plans, 'Composition needs a name and timelines')
    checked=[validate(p) for p in plans]
    duration=checked[0]['duration_s']; tracks={}
    for p in checked:
        require(p['duration_s']==duration, 'Composition needs the same declared clock and duration')
        require(not set(tracks).intersection(p['tracks']), 'Two writers for the same joint')
        tracks.update(copy.deepcopy(p['tracks']))
    return validate({'schema':SCHEMA,'name':name,'duration_s':duration,'tracks':tracks})


def references():
    left=arm_recipe(offsets={'left':0.,'right':2.})
    right=arm_recipe(offsets={'left':2.,'right':0.})
    torso=torso_recipe(); opposite=copy.deepcopy(torso)
    opposite['name']='torso_turn_mirrored'
    for track in opposite['tracks'].values():
        track['knots']=[[t,-v if v else 0.] for t,v in track['knots']]
        for h in track['holds']:h['angle_deg']=-h['angle_deg']
    return {'arms_reference':left,'torso_reference':torso,
            'left_lead_turn':compose('left_lead_with_left_then_right_turn',left,torso),
            'right_lead_turn':compose('right_lead_with_right_then_left_turn',right,opposite)}


def validate_mirror(rig, neutral, plans, compare_pose, evaluate):
    maximum=orientation=0.
    for i in range(1401):
        a=evaluate(neutral,plans['left_lead_turn'],i/100.)
        b=evaluate(neutral,plans['right_lead_turn'],i/100.)
        m,q,_,_=compare_pose(rig,a,b,reflect=True)
        maximum=max(maximum,m);orientation=max(orientation,q)
    require(maximum<1e-12 and orientation<1e-8, 'Combined desired trajectories are not geometric mirrors')
    return {'status':'COMBINED_REFERENCE_REFLECTION_VERIFIED','samples':1401,
            'maximum_joint_position_difference_m':maximum,'maximum_world_orientation_difference_deg':orientation,
            'scope':'Desired geometry only. Physical trials are run separately; reflection is never a state repair.'}
