"""Foot-state acceptance uses the actual shoe surface, not foot capsules."""
import math
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from kinematics import make_dancer
from foot_states import generate_foot_state
from surface_geometry import body_capsules, evaluate_surface
from shoe_geometry import shoe_mesh
rig=make_dancer()
assert len(rig.joints)==32
assert len(body_capsules(rig))==25
cases=[('Flat',0,0,0.),('Demi-pointe',-35,35,0.),('Pointed',-60,-10,.15)]
states={}
print('Configuration | Root Z | Heel surface | Forefoot surface | Shoe minimum')
for name,a,m,gap in cases:
    state=generate_foot_state(rig,a,m,gap); states[name]=state; surface=state['surface']
    assert len(surface['clearances'])==27
    assert abs(surface['minimum_clearance']-gap)<1e-9
    for side in ('left','right'):
        vertices,faces=shoe_mesh(state['positions'],state['orientations'],side)
        assert vertices==surface['shoes'][side]['vertices']
        assert faces==surface['shoes'][side]['faces']
        assert abs(min(v[2] for v in vertices)-gap)<1e-9
        assert abs(surface['clearances'][f'{side}_shoe']-gap)<1e-9
        if name=='Flat':
            for region in ('heel','forefoot'):
                assert abs(surface['shoe_region_samples'][f'{side}_{region}']['clearance'])<1e-9
        elif name=='Demi-pointe':
            assert abs(surface['shoe_region_samples'][f'{side}_forefoot']['clearance'])<1e-9
            assert surface['shoe_region_samples'][f'{side}_heel']['clearance']>.08
        else:
            assert state['positions'][f'{side}_toe'][2]<state['positions'][f'{side}_ankle'][2]-.15
    heel=surface['shoe_region_samples']['left_heel']['clearance']
    fore=surface['shoe_region_samples']['left_forefoot']['clearance']
    print(f'{name:13s} | {state["root_position"][2]:6.3f} | {heel:+.4f} m | {fore:+.4f} m | {surface["clearances"]["left_shoe"]:+.4f} m')
for bad in (-.1,math.inf,math.nan):
    try: generate_foot_state(rig,0,0,bad)
    except ValueError: pass
    else: raise AssertionError('Invalid ground gap accepted')
print('PASS: Flat heel and forefoot mesh surfaces contact the floor')
print('PASS: Demi-pointe forefoot mesh contact, heel elevated')
print('PASS: Pointed shoe mesh has 0.15 m clearance')
print('PASS: Same 32-joint rig, 25 body capsules and two shoe surfaces')
