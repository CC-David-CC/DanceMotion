"""Read-only lower-body observations supplement the shared named-joint scorer.

Every recorded native state is checked. Sole landmarks are fixed material points
already used by the existing runner, now measured in Z as well as XY. Near-floor
geometry and total floor reaction do not establish the load borne by each foot.
"""
from __future__ import annotations
import copy
import gzip
import io
import math
import joint_timeline as jt
from lower_reference import SETTLED_WINDOW, HOLD_WINDOW, RECOVERY_WINDOW, design_geometry

LIMITS={
    'minimum_descent_fraction':0.75,
    'maximum_leg_height_tracking_rms_m':0.010,
    'maximum_recovered_leg_height_error_m':0.005,
    'maximum_sole_marker_height_m':0.005,
    'minimum_sole_marker_height_m':-0.005,
    'maximum_foot_rotation_after_settling_deg':3.0,
}
# These are the unchanged runner's heel and toe-side material landmarks.
MARKERS={s+'_'+region:(s+'_'+frame,local)
         for s in ('left','right')
         for region,frame,local in [('heel','ankle',(0.,-.045,-.10)),('forefoot','mtp',(0.,.05,-.04))]}


def between(t,w):return w[0]-1e-9<=t<=w[1]+1e-9


def count(w,dt,steps=None):
    a=max(0,math.ceil((w[0]-1e-9)/dt));b=math.floor((w[1]+1e-9)/dt)
    if steps is not None:b=min(b,steps)
    return max(0,b-a+1)


def observed_pose(rig,person):
    xyz,q=rig.forward(person['local_rotations'],person['root_position'])
    markers={}
    for name,(frame,local) in MARKERS.items():
        rotated=jt.multiply(jt.multiply(q[frame],(0.,*local)),jt.inverse(q[frame]))[1:]
        markers[name]=[a+b for a,b in zip(xyz[frame],rotated)]
    return {'pelvis_z_m':float(xyz[rig.root][2]),
            'leg_height_m':float(xyz[rig.root][2]-(xyz['left_ankle'][2]+xyz['right_ankle'][2])/2),
            'markers_world_m':markers,
            'foot_orientations':{s:tuple(q[s+'_ankle']) for s in ('left','right')}}


def analyze(out,summary,reference,bridge):
    path=out/summary['trace_file'];raw=path.read_bytes()
    jt.require(bridge.digest(raw)==summary['trace_sha256'],'Lower-body trace digest mismatch')
    dt=summary['timestep_s'];steps=summary['integration_steps']
    jt.require(jt.finite(dt) and dt>0 and isinstance(steps,int) and not isinstance(steps,bool) and steps>=0,'Invalid measurement clock')
    sums={k:0. for k in ('settled','hold','recovery')};counts={k:0 for k in sums}
    windows={'settled':SETTLED_WINDOW,'hold':HOLD_WINDOW,'recovery':reference.specification()['recovery_window_s']}
    lo={n:None for n in MARKERS};hi=dict(lo);rotation={'left':0.,'right':0.}
    origin=None;position_drift=0.;n=0;measured_n=0;error2=0.;maximum_error=0.;worst=None
    phases=[{'window_s':w,'samples':0,'sum_squared_error':0.} for w in reference.specification()['phase_windows_s']]
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        for line in stream:
            row=bridge.strict_json(line);t=row['time_seconds']
            jt.require(jt.finite(t) and abs(t-n*dt)<1e-8,'Lower-body trace clock mismatch')
            actual=row['qpos'];target=row['target_qpos'];expected=reference(t)
            jt.require(len(actual)==len(target)==len(expected)==reference.nq and all(jt.finite(x) for x in (*actual,*target)), 'Invalid recorded lower-body state')
            jt.require(max(abs(a-b) for a,b in zip(target,expected))<1e-10,'Lower-body recorded target changed')
            p=reference.pp.canonical_from_qpos(reference.rig,actual,reference.mapping,reference.profile,reference.neutral()['id'])
            got=observed_pose(reference.rig,p);want=observed_pose(reference.rig,reference.person_at(t))
            jt.require(jt.finite(row['pelvis_z_m']) and abs(got['pelvis_z_m']-row['pelvis_z_m'])<1e-9,'Recorded pelvis position differs from actual state')
            e=got['leg_height_m']-want['leg_height_m']
            if t>=.5-1e-9:
                measured_n+=1;error2+=e*e
                if abs(e)>maximum_error:maximum_error,worst=abs(e),t
                if origin is None:origin=copy.deepcopy(got)
                for name,point in got['markers_world_m'].items():
                    value=point[2];lo[name]=value if lo[name] is None else min(lo[name],value)
                    hi[name]=value if hi[name] is None else max(hi[name],value)
                    position_drift=max(position_drift,math.dist(point[:2],origin['markers_world_m'][name][:2]))
                for side,q in got['foot_orientations'].items():
                    rotation[side]=max(rotation[side],jt.rotation_distance_deg(q,origin['foot_orientations'][side]))
            for k,w in windows.items():
                if between(t,w):sums[k]+=got['leg_height_m'];counts[k]+=1
            for phase in phases:
                if between(t,phase['window_s']):
                    phase['samples']+=1;phase['sum_squared_error']+=e*e
            n+=1
    jt.require(n==summary['trace_samples']==steps+1 and abs(t-summary['duration_s'])<1e-8,'Lower-body recording coverage changed')
    if measured_n and 'foot_landmark_drift_after_half_second_m' in summary:
        jt.require(abs(position_drift-summary['foot_landmark_drift_after_half_second_m'])<1e-8, 'Independent foot drift disagrees with native recorder')
    means={k:sums[k]/counts[k] if counts[k] else None for k in sums}
    ideal=design_geometry(reference.rig)['ideal_pelvis_drop_m']
    delta=means['settled']-means['hold'] if means['settled'] is not None and means['hold'] is not None else None
    recovery=abs(means['recovery']-means['settled']) if means['recovery'] is not None and means['settled'] is not None else None
    return {'schema':'dancemotion.lower_body_observations.v1','states_checked':n,
            'after_settling_samples':measured_n,'window_samples':counts,'mean_leg_height_m':means,
            'ideal_pelvis_drop_m':ideal,'measured_bend_descent_m':delta,'recovered_leg_height_error_m':recovery,
            'leg_height_tracking_rms_m':math.sqrt(error2/measured_n) if measured_n else None,
            'leg_height_tracking_max_error_m':maximum_error if measured_n else None,'worst_leg_height_time_s':worst,
            'phase_tracking':[{'window_s':p['window_s'],'samples':p['samples'],
                               'rms_error_m':math.sqrt(p['sum_squared_error']/p['samples']) if p['samples'] else None} for p in phases],
            'sole_material_marker_min_z_m':lo,'sole_material_marker_max_z_m':hi,
            'maximum_foot_rotation_after_settling_deg':rotation,
            'maximum_xy_marker_drift_after_settling_m':position_drift if measured_n else None,
            'leg_height_definition':'Pelvis Z minus mean left/right ankle Z; invariant under whole-body translation.',
            'limitations':['Four fixed mechanical sole landmarks, not rendered-shoe surface visibility.',
                           'Both feet near the floor plus aggregate support is not a per-foot force/load-balance measurement.',
                           'Recorded native states, not continuous-time extrema; no simulation or physical-state correction in analysis.']}


def verdict(summary,metrics,reference):
    """Fail missing physical coverage; reject malformed evidence instead of hiding it."""
    dt,steps=summary['timestep_s'],summary['integration_steps'];end=summary['duration_s']
    jt.require(metrics['states_checked']==summary['trace_samples']==steps+1,'Lower observation count mismatch')
    jt.require(metrics['after_settling_samples']==count((.5,reference.specification()['timeline']['duration_s']),dt,steps),'Lower settled coverage mismatch')
    windows={'settled':SETTLED_WINDOW,'hold':HOLD_WINDOW,'recovery':reference.specification()['recovery_window_s']}
    jt.require(set(metrics['window_samples'])==set(metrics['mean_leg_height_m'])==set(windows),'Lower window coverage changed')
    available=True
    for k,w in windows.items():
        n=metrics['window_samples'][k];value=metrics['mean_leg_height_m'][k]
        jt.require(n==count(w,dt,steps) and ((n==0 and value is None) or (n>0 and jt.finite(value))),'Invalid lower window metric')
        available=available and n==count(w,dt) and end>=w[1]-1e-8
    for key in ('measured_bend_descent_m','recovered_leg_height_error_m','leg_height_tracking_rms_m','leg_height_tracking_max_error_m','maximum_xy_marker_drift_after_settling_m'):
        jt.require(metrics[key] is None or jt.finite(metrics[key]),'Nonfinite lower observation: '+key)
    for key in ('recovered_leg_height_error_m','leg_height_tracking_rms_m','leg_height_tracking_max_error_m','maximum_xy_marker_drift_after_settling_m'):
        jt.require(metrics[key] is None or metrics[key]>=0, 'Negative lower error metric')
    ideal=design_geometry(reference.rig)['ideal_pelvis_drop_m']
    jt.require(metrics['ideal_pelvis_drop_m']==ideal and ideal>0,'Bend design height changed')
    vals=metrics['mean_leg_height_m']
    wanted=vals['settled']-vals['hold'] if vals['settled'] is not None and vals['hold'] is not None else None
    returned=abs(vals['recovery']-vals['settled']) if vals['recovery'] is not None and vals['settled'] is not None else None
    jt.require(metrics['measured_bend_descent_m']==wanted and metrics['recovered_leg_height_error_m']==returned,'Inconsistent descent/recovery summary')
    for k in ('sole_material_marker_min_z_m','sole_material_marker_max_z_m'):
        jt.require(set(metrics[k])==set(MARKERS) and all(v is None or jt.finite(v) for v in metrics[k].values()),'Missing/nonfinite sole measurement')
    for name in MARKERS:
        a,b=metrics['sole_material_marker_min_z_m'][name],metrics['sole_material_marker_max_z_m'][name]
        jt.require((a is None and b is None and metrics['after_settling_samples']==0) or
                   (jt.finite(a) and jt.finite(b) and a<=b),'Invalid sole bounds')
    rotations=metrics['maximum_foot_rotation_after_settling_deg']
    jt.require(set(rotations)=={'left','right'} and all(jt.finite(v) and v>=0 for v in rotations.values()),'Missing foot orientation')
    phases=metrics['phase_tracking'];windows_phase=reference.specification()['phase_windows_s']
    jt.require(len(phases)==len(windows_phase),'Missing lower-body phase')
    phase_pass=[]
    for p,w in zip(phases,windows_phase):
        n=p['samples'];v=p['rms_error_m']
        jt.require(p['window_s']==w and n==count(w,dt,steps) and ((n==0 and v is None) or(n>0 and jt.finite(v) and v>=0)), 'Lower phase inconsistent')
        phase_pass.append(n==count(w,dt) and v is not None and v<=LIMITS['maximum_leg_height_tracking_rms_m'])
    checks={
        'lower_body_full_measurement_windows':bool(available),
        'pelvis_descends_relative_to_feet':wanted is not None and wanted>=LIMITS['minimum_descent_fraction']*ideal,
        'leg_height_tracks_every_phase':all(phase_pass),
        'leg_height_returns':returned is not None and returned<=LIMITS['maximum_recovered_leg_height_error_m'],
        'both_heel_and_forefoot_landmarks_near_floor':metrics['after_settling_samples']>0 and
            all(v is not None and v>=LIMITS['minimum_sole_marker_height_m'] for v in metrics['sole_material_marker_min_z_m'].values()) and
            all(v is not None and v<=LIMITS['maximum_sole_marker_height_m'] for v in metrics['sole_material_marker_max_z_m'].values()),
        'both_foot_orientations_remain_near_settled':metrics['after_settling_samples']>0 and all(v<=LIMITS['maximum_foot_rotation_after_settling_deg'] for v in rotations.values())}
    return {'passed':all(checks.values()),'checks':checks,'failed_checks':[k for k,v in checks.items() if not v],
            'limits':dict(LIMITS),'meaning':'Additional shallow-bend observations; all original joint/contact/posture gates must also pass.'}
