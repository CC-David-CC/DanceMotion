"""Add the reference-size left-foot hold and its subsequent landing to the lab conversation."""
import json
from score import here
import numpy as np

site=here.parents[2]/'site/6'
rows=json.loads((here/'swing-pitch-pressure-level-flat-hips-brake-center-gated-results.json').read_text())
row,=[r for r in rows if r['stance']=='left' and r['scale']==1]
folder=here.parents[1]/row['physics']['trial']
with np.load(here/'blender-hold/motion.npz') as clip:
    first=clip['time_s'][0]
with np.load(folder/'motion.npz') as data:
    t=data['time_s']
    loads=data['ground_normal_N_left_right_other']
    both=(loads[:,:2]>0).all(axis=1)&(loads[:,2]==0)
hold=row['physics']['stance']['left']['upright_within_15deg']
start,end=hold['interval_s']
land=t[(t>end)&both][0]
impact=row['first_nonsole_load_s']
shared=dict(session='One-foot balance and landing on the experimental roll-ankle rig',
            subject='Reference-size simulated dancer standing on the left foot and lifting the right',
            producer='MuJoCo 50 Hz; authored two-link target, stance-pressure feedback and swing pitch leveling',
            motion_sha256=row['physics']['motion_sha256'])
events=[
    dict(**shared,id='balance-left-upright',label='Upright one-foot hold in two Blender views',
         video='upright-hold-two-views.mp4',start_s=round(start-first,2),end_s=round(end-first,2),
         simulation_interval_s=[start,end],duration_s=hold['duration_s'],
         measurement='Left sole alone loaded, right shoe at least 3 cm clear, stance slip at most 2 cm, pelvis within 15 degrees of upright.',
         views=['front','oblique'],scope='Excerpt through touchdown. The full sequence failed recovery.'),
    dict(**shared,id='balance-left-landing',label='Touchdown and fall after the left-foot hold',
         video='stance-pressure-lift.mp4',start_s=round(land-t[0],2),end_s=round(impact-t[0]+.20,2),
         first_measured_double_support_after_hold_s=float(land),first_nonsole_floor_load_s=impact,
         outcome='The right foot touched down; the dancer later tipped and did not recover upright double support.',
         scope='Times of measured events are in simulation seconds; the full paired replay starts with left stance.')]
for run in json.loads((here/'recovery-audit.json').read_text()):
    if run['scale']!=1:
        continue
    side=run['stance']
    video=f'balance-{side}-1-two-views.mp4'
    shared=dict(session='Successful early-return one-foot balance and upright recovery',
                subject=f'Reference-size simulated dancer balancing on the {side} foot',
                video=video,producer='50 Hz free-root MuJoCo, authored motion, roll-ankle controller, early inward transfer',
                motion_sha256=run['motion_sha256'],views=['front','oblique'])
    start,end=run['hold']['interval_s']
    events.extend([
        dict(**shared,id=f'early-{side}-hold',label=f'Successful {side}-foot balance before landing',
             start_s=round(start-.02,2),end_s=round(end-.02,2),duration_s=run['hold']['duration_s'],
             simulation_interval_s=[start,end],measurement='Upright within 15 degrees, >=3 cm shoe clearance, <=2 cm slip, only stance shoe carrying floor load.'),
        dict(**shared,id=f'early-{side}-landing',label=f'Controlled landing after successful {side}-foot balance',
             start_s=round(run['continuous_double_support_from_s']-.02,2),end_s=18.04,
             touchdown_simulation_s=run['touchdown_s'],final_max_pelvis_tilt_deg=run['final_max_pelvis_tilt_deg'],
             outcome='Recovered upright double support. Both shoes remained loaded from this interval through the end; no other body part took floor load.',
             method='Started shifting inward while the free shoe was descending. Bilateral ankle pressure feedback continued after touchdown.')])
path=site/'events.json'
catalog=json.loads(path.read_text())
catalog['events']=[e for e in catalog['events'] if e['id'] not in {r['id'] for r in events}]+events
path.write_text(json.dumps(catalog,indent=2)+'\n')
