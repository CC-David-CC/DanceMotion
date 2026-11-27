"""Read actual/target traces once; score named tracks, held joints and relative orientation.

This contains no integrator, controller, engine-state writes or pose correction.
The numerical posture/contact bounds are supplied from the accepted scorer.
"""
from __future__ import annotations
import gzip
import io
import math
from joint_timeline import require, finite, inverse, multiply, rotation_distance_deg, rotation_component_deg, heading_deg


def in_window(t, window):
    return window[0]-1e-9 <= t <= window[1]+1e-9


def expected_samples(window, dt, steps=None):
    first=math.ceil((window[0]-1e-9)/dt);last=math.floor((window[1]+1e-9)/dt)
    if steps is not None:last=min(last,steps)
    return max(0,last-first+1)


def _rms(total,n): return math.sqrt(total/n) if n else None


def relative_rotation(rig, person, from_joint, to_joint):
    _,world=rig.forward(person['local_rotations'],person['root_position'])
    require(from_joint in world and to_joint in world, 'Missing relative-orientation frame')
    return multiply(inverse(world[from_joint]),world[to_joint]),world


def relative_probe(reference):
    """Declare chest-relative-to-pelvis measurements from its spine tracks.

The relationship is a measurement, not another motion representation. Targets
are evaluated from the authoritative named-joint timeline.
"""
    plan=reference.specification()['timeline']
    require({'lumbar','thoracic'} <= set(plan['tracks']), 'Relative torso probe needs both spine tracks')
    a,b=plan['tracks']['lumbar'],plan['tracks']['thoracic']
    require(a['active_window_s']==b['active_window_s'] and [h['window_s'] for h in a['holds']]==[h['window_s'] for h in b['holds']], 'Spine probe windows differ')
    holds=[]
    for h in a['holds']:
        start,end=h['window_s']; q,_=relative_rotation(reference.rig,reference.person_at((start+end)/2),'pelvis','chest')
        angle=heading_deg(q)
        require(abs(angle)>1e-6, 'Relative-turn plateau is zero')
        holds.append({'window_s':list(h['window_s']),'angle_deg':angle})
    return {'from_joint':'pelvis','to_joint':'chest','active_window_s':list(a['active_window_s']),
            'holds':holds,'rotation_error':'full relative quaternion geodesic',
            'signed_reach':'local +Y heading projected into pelvis XY; positive about pelvis +Z'}


def analyze(mj,np,model,out,summary,reference,bindings,mapping,bridge,probe=None):
    raw=(out/summary['trace_file']).read_bytes()
    require(bridge.digest(raw)==summary['trace_sha256'], 'Trace digest mismatch')
    spec=reference.specification();plan=spec['timeline'];tracks=plan['tracks']
    dofs={}
    for c in bindings:dofs.setdefault(c['joint'],[]).append(c['dof_address'])
    require(set(tracks)<=set(dofs)==set(reference.controlled), 'Controlled-joint coverage differs')
    tracked=tuple(dofs);held=tuple(j for j in tracked if j not in tracks)
    windows={j:tracks[j]['active_window_s'] if j in tracks else [.5,plan['duration_s']-1] for j in tracked}
    squares=dict.fromkeys(tracked,0.);counts=dict.fromkeys(tracked,0);tails=dict(squares);tail_n=0
    phases=[{'window_s':w,'samples':0,'squares':dict(squares)} for w in spec['phase_windows_s']]
    holds=[{'joint':j,'index':i,**h,'samples':0,'sum_signed_deg':0.,'peak_signed_deg':None}
           for j,t in tracks.items() for i,h in enumerate(t['holds'])]
    neutral=reference.neutral()
    reference_probe=relative_probe(reference) if probe is not None else None
    require(probe==reference_probe, 'Relative probe differs from declared reference')
    rh=[{**h,'samples':0,'sum_signed_deg':0.,'peak_signed_deg':None} for h in probe['holds']] if probe else []
    rp=[{'window_s':p['window_s'],'samples':0,'squares':0.} for p in phases] if probe else []
    rel_square=rel_tail=0.;rel_n=rel_tail_n=0;rel_min=math.inf;rel_max=-math.inf
    pelvis_yaw_max=0.;foot_yaw={s:0. for s in ('left','right')};foot_reference=None
    error=np.empty(model.nv);seen=no_contact=saturated=0;maximum=tilt=0.;z=math.inf;t=0.
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        for line in stream:
            row=bridge.strict_json(line);t=row['time_seconds']
            require(finite(t) and abs(t-seen*summary['timestep_s'])<1e-8, 'Trace clock mismatch')
            actual=np.asarray(row['qpos'],dtype=float);stored=np.asarray(row['target_qpos'],dtype=float);expected=np.asarray(reference(t),dtype=float)
            require(actual.shape==stored.shape==expected.shape==(model.nq,) and np.all(np.isfinite(actual)) and np.all(np.isfinite(stored)) and np.max(np.abs(stored-expected))<1e-10, 'Recorded target differs from named-joint timeline')
            # The accepted decoder checks quaternion/state representation and
            # preserves (rather than clamps) soft joint-limit excursions.
            person=reference.pp.canonical_from_qpos(reference.rig,actual,mapping,reference.profile,neutral['id'])
            mj.mj_differentiatePos(model,error,1.,actual,expected)
            require(np.all(np.isfinite(error)), 'Nonfinite geodesic tracking error')
            errs={j:math.degrees(float(np.linalg.norm(error[d]))) for j,d in dofs.items()}
            worst=max(errs.values());rms=math.sqrt(sum(v*v for v in errs.values())/len(errs))
            require(abs(math.radians(worst)-row['joint_max_error_rad'])<1e-8 and abs(math.radians(rms)-row['joint_rms_error_rad'])<1e-8, 'Stored tracking summary disagrees with actual and target states')
            require(all(finite(row[k]) for k in ('root_tilt_deg','pelvis_z_m')), 'Nonfinite physical measurement')
            n=row['saturated_channels'];nf=row['active_floor_contacts']
            require(isinstance(n,int) and not isinstance(n,bool) and 0<=n<=len(bindings) and isinstance(nf,int) and not isinstance(nf,bool) and nf>=0, 'Invalid actuator/contact count')
            maximum=max(maximum,worst);tilt=max(tilt,row['root_tilt_deg']);z=min(z,row['pelvis_z_m']);saturated+=n
            if t>=.5-1e-9 and nf==0:no_contact+=1
            for j in tracked:
                if in_window(t,windows[j]):counts[j]+=1;squares[j]+=errs[j]**2
            if in_window(t,spec['recovery_window_s']):
                tail_n+=1
                for j in tracked:tails[j]+=errs[j]**2
            for p in phases:
                if in_window(t,p['window_s']):
                    p['samples']+=1
                    for j in tracked:p['squares'][j]+=errs[j]**2
            for h in holds:
                if in_window(t,h['window_s']):
                    j=h['joint'];base=neutral['local_rotations'].get(j,(1.,0.,0.,0.));q=person['local_rotations'][j]
                    delta=multiply(inverse(base),q)
                    signed=math.copysign(1.,h['angle_deg'])*rotation_component_deg(delta,tracks[j]['axis'])
                    h['samples']+=1;h['sum_signed_deg']+=signed
                    h['peak_signed_deg']=signed if h['peak_signed_deg'] is None else max(h['peak_signed_deg'],signed)
            if probe:
                q,world=relative_rotation(reference.rig,person,probe['from_joint'],probe['to_joint'])
                want,_=relative_rotation(reference.rig,reference.person_at(t),probe['from_joint'],probe['to_joint'])
                geodesic=rotation_distance_deg(q,want);yaw=heading_deg(q)
                rel_min=min(rel_min,yaw);rel_max=max(rel_max,yaw)
                pelvis_yaw_max=max(pelvis_yaw_max,abs(heading_deg(world['pelvis'])))
                if t>=.5-1e-9:
                    if foot_reference is None:foot_reference={s:world[s+'_ankle'] for s in foot_yaw}
                    for s in foot_yaw:
                        foot_yaw[s]=max(foot_yaw[s],abs(heading_deg(multiply(inverse(foot_reference[s]),world[s+'_ankle']))))
                if in_window(t,probe['active_window_s']):rel_n+=1;rel_square+=geodesic**2
                if in_window(t,spec['recovery_window_s']):rel_tail_n+=1;rel_tail+=geodesic**2
                for p in rp:
                    if in_window(t,p['window_s']):p['samples']+=1;p['squares']+=geodesic**2
                for h in rh:
                    if in_window(t,h['window_s']):
                        signed=math.copysign(1.,h['angle_deg'])*yaw
                        h['samples']+=1;h['sum_signed_deg']+=signed
                        h['peak_signed_deg']=signed if h['peak_signed_deg'] is None else max(h['peak_signed_deg'],signed)
            seen+=1
    require(seen==summary['trace_samples']==summary['integration_steps']+1 and abs(t-summary['duration_s'])<1e-8, 'Trace coverage/end differs')
    def finish_hold(h):
        h=dict(h);n=h['samples'];h['mean_signed_deg']=h.pop('sum_signed_deg')/n if n else None
        return h
    holds=[finish_hold(h) for h in holds]
    return {'samples_recomputed':seen,
            'active_per_joint_rms_deg':{j:_rms(squares[j],counts[j]) for j in tracks},
            'tail_per_joint_rms_deg':{j:_rms(tails[j],tail_n) for j in tracks},
            'held_joint_rms_deg':{j:_rms(squares[j],counts[j]) for j in held},
            'tail_held_joint_rms_deg':{j:_rms(tails[j],tail_n) for j in held},
            'active_per_joint_samples':counts,'tail_samples':tail_n,
            'phase_tracking':[{'window_s':p['window_s'],'samples':p['samples'],'per_joint_rms_deg':{j:_rms(v,p['samples']) for j,v in p['squares'].items()}} for p in phases],
            'signed_hold_reach':holds,
            # Same projection definition as the historical arm scorer, retained
            # for the full baseline reproduction comparison, not a second score.
            'peak_hold_reach_deg':{j:max([0.]+[h['peak_signed_deg'] for h in holds if h['joint']==j and h['peak_signed_deg'] is not None]) for j in tracks},
            'maximum_joint_error_deg':maximum,'maximum_root_tilt_deg':tilt,'minimum_pelvis_z_m':z,
            'samples_without_floor_contact_after_settling':no_contact,'saturation_fraction':saturated/(seen*len(bindings)),
            'relative_orientation':{'probe':probe,'active_samples':rel_n,'active_rms_deg':_rms(rel_square,rel_n),
                'recovery_samples':rel_tail_n,'recovery_rms_deg':_rms(rel_tail,rel_tail_n),
                'yaw_range_deg':[rel_min,rel_max], 'signed_hold_reach':[finish_hold(h) for h in rh],
                'phase_tracking':[{'window_s':p['window_s'],'samples':p['samples'],'rms_deg':_rms(p['squares'],p['samples'])} for p in rp],
                'maximum_absolute_pelvis_world_yaw_deg':pelvis_yaw_max,'maximum_foot_heading_change_after_settling_deg':foot_yaw,
                'heading_is_diagnostic_not_a_new_world_space_lock':True} if probe else None,
            'source':'all recorded integration states; quaternion-aware errors; original targets regenerated on the same clock; no simulation rerun'}


def verdict(summary, metrics, independent, reference, limits, probe=None):
    spec=reference.specification();plan=spec['timeline'];tracks=plan['tracks'];controlled=set(reference.controlled);held=controlled-set(tracks)
    for key,scope in [('active_per_joint_rms_deg',set(tracks)),('tail_per_joint_rms_deg',set(tracks)),('held_joint_rms_deg',held),('tail_held_joint_rms_deg',held)]:
        require(set(metrics[key])==scope and all(v is None or (finite(v) and v>=0) for v in metrics[key].values()), 'Missing/invalid per-joint metric')
    for key in ('maximum_joint_error_deg','maximum_root_tilt_deg','minimum_pelvis_z_m','saturation_fraction'):
        require(finite(metrics[key]), 'Nonfinite motion metric')
    require(0<=metrics['saturation_fraction']<=1 and metrics['maximum_joint_error_deg']>=0 and metrics['maximum_root_tilt_deg']>=0, 'Invalid motion metric')
    require(set(independent)=={'original_95_arm_pairs','all_enabled_capsule_pairs'}, 'Independent geometry scopes differ')
    for audit in independent.values():
        require(finite(audit['minimum_gap_m']) and audit['samples']==summary['canonical_samples'] and audit['within_experimental_5mm_contact_budget']==(audit['minimum_gap_m']>=-.005), 'Independent geometry verdict inconsistent')
    dt=summary['timestep_s'];steps=summary['integration_steps'];end=summary['duration_s']
    require(finite(dt) and dt>0 and isinstance(steps,int) and steps>=0 and finite(end) and end>=0, 'Invalid summary clock')
    require(metrics['samples_recomputed']==summary['trace_samples']==steps+1, 'Metric coverage changed')
    for j,n in metrics['active_per_joint_samples'].items():
        window=tracks[j]['active_window_s'] if j in tracks else [.5,plan['duration_s']-1]
        require(n==expected_samples(window,dt,steps), 'Active metric sample count differs')
    require(set(metrics['active_per_joint_samples'])==controlled, 'Active count joint coverage changed')
    require(metrics['tail_samples']==expected_samples(spec['recovery_window_s'],dt,steps), 'Recovery count differs')
    limit=limits['joint_rms_error_max_deg']
    good=lambda xs: all(v is not None and v<=limit for v in xs)
    phases=metrics['phase_tracking'];require(len(phases)==len(spec['phase_windows_s']), 'Missing phase')
    phase_results=[]
    for p,w in zip(phases,spec['phase_windows_s']):
        require(p['window_s']==w and p['samples']==expected_samples(w,dt,steps) and set(p['per_joint_rms_deg'])==controlled, 'Phase data differs from schedule/clock')
        require(all((v is None and p['samples']==0) or (p['samples']>0 and finite(v) and v>=0) for v in p['per_joint_rms_deg'].values()), 'Invalid phase RMS')
        full=p['samples']==expected_samples(w,dt) and end>=w[1]-1e-8
        phase_results.append(full and good(p['per_joint_rms_deg'].values()))
    def hold_checks(actual,expected):
        require(len(actual)==len(expected), 'Missing signed hold')
        results=[]
        for got,want in zip(actual,expected):
            for k,v in want.items():require(got[k]==v, 'Hold scope differs')
            w=want['window_s'];n=got['samples']
            require(n==expected_samples(w,dt,steps), 'Hold clock/count differs')
            require(all((v is None and n==0) or (n>0 and finite(v)) for v in (got['mean_signed_deg'],got['peak_signed_deg'])), 'Invalid signed reach')
            results.append(n==expected_samples(w,dt) and n>0 and end>=w[1]-1e-8 and got['mean_signed_deg']>=.75*abs(want['angle_deg']))
        return all(results)
    expected=[{'joint':j,'index':i,**h} for j,t in tracks.items() for i,h in enumerate(t['holds'])]
    reaches=hold_checks(metrics['signed_hold_reach'],expected)
    tail=summary['tail'];have_tail=tail['samples']>0
    require(summary['weight_N']>0 and finite(summary['weight_N']), 'Invalid weight')
    for k in ('maximum_limit_excess_deg','minimum_contact_distance_m','foot_landmark_drift_after_half_second_m'):
        require(finite(summary[k]), 'Nonfinite physical summary')
    require(finite(summary['self_contact_observations']['minimum_gap_capped_m']), 'Nonfinite self-distance')
    checks={
        'complete_duration':summary['completed'] and abs(end-plan['duration_s'])<1e-8,
        'every_signed_hold_reached':reaches,
        'each_commanded_joint_tracks':good(metrics['active_per_joint_rms_deg'].values()),
        'uncommanded_joints_track_neutral':good(metrics['held_joint_rms_deg'].values()),
        'every_phase_tracks':all(phase_results),
        'whole_trajectory_joint_error':metrics['maximum_joint_error_deg']<=limits['joint_max_error_max_deg'],
        'whole_trajectory_upright':metrics['maximum_root_tilt_deg']<=limits['root_tilt_max_deg'],
        'whole_trajectory_height':summary['initial_pelvis_z_m']-metrics['minimum_pelvis_z_m']<=limits['root_height_loss_max_m'],
        'joint_limit_excess':summary['maximum_limit_excess_deg']<=limits['joint_limit_excess_max_deg'],
        'floor_contact_budget':summary['minimum_contact_distance_m']>=-limits['maximum_contact_penetration_m'],
        'self_contact_budget':summary['self_contact_observations']['minimum_gap_capped_m']>=-limits['maximum_contact_penetration_m'],
        'independent_capsule_budget':all(v['within_experimental_5mm_contact_budget'] for v in independent.values()),
        'feet_only_support':summary['nonsole_support_samples']==0,
        'floor_contact_after_settling':metrics['samples_without_floor_contact_after_settling']==0,
        'feet_not_sliding':summary['foot_landmark_drift_after_half_second_m']<=limits['foot_landmark_drift_max_m'],
        'bounded_saturation':metrics['saturation_fraction']<=limits['maximum_tail_saturation_fraction'],
        'final_rest_available':have_tail and metrics['tail_samples']==expected_samples(spec['recovery_window_s'],dt),
        'final_rest_quiet':have_tail and finite(tail['com_speed_rms_m_s']) and tail['com_speed_rms_m_s']<=limits['com_speed_rms_max_m_s'],
        'final_rest_support':have_tail and finite(tail['mean_floor_force_N']) and limits['mean_floor_force_min_weight']<=tail['mean_floor_force_N']/summary['weight_N']<=limits['mean_floor_force_max_weight'],
        'all_joints_return':good(metrics['tail_per_joint_rms_deg'].values()) and good(metrics['tail_held_joint_rms_deg'].values()),
        'no_external_support_or_state_overwrite':summary['pose_assignments_after_initialization']==0 and summary['external_forces_or_root_actuators'] is False}
    rel=metrics['relative_orientation']
    require((probe is None)==(rel is None), 'Missing/unexpected relative-orientation measurement')
    if probe:
        require(rel['probe']==probe==relative_probe(reference), 'Relative probe changed')
        require(rel['active_samples']==expected_samples(probe['active_window_s'],dt,steps) and rel['recovery_samples']==metrics['tail_samples'], 'Relative measurement clock differs')
        require(len(rel['phase_tracking'])==len(spec['phase_windows_s']), 'Missing relative phase')
        rphase=[]
        for p,w in zip(rel['phase_tracking'],spec['phase_windows_s']):
            require(p['window_s']==w and p['samples']==expected_samples(w,dt,steps), 'Relative phase clock differs')
            require((p['samples']==0 and p['rms_deg'] is None) or (p['samples']>0 and finite(p['rms_deg']) and p['rms_deg']>=0), 'Invalid relative phase error')
            rphase.append(p['samples']==expected_samples(w,dt) and good([p['rms_deg']]))
        for key,nkey in [('active_rms_deg','active_samples'),('recovery_rms_deg','recovery_samples')]:
            require((rel[nkey]==0 and rel[key] is None) or (rel[nkey]>0 and finite(rel[key]) and rel[key]>=0), 'Invalid relative error')
        checks.update({'chest_turns_relative_to_pelvis_both_directions':hold_checks(rel['signed_hold_reach'],probe['holds']),
            'relative_orientation_tracks':good([rel['active_rms_deg']]),'relative_orientation_every_phase':all(rphase),
            'relative_orientation_returns':good([rel['recovery_rms_deg']])})
    passed=all(checks.values())
    return {'status':'BOUNDED_JOINT_MOTION_ESTABLISHED' if passed else 'JOINT_MOTION_NOT_ESTABLISHED',
            'passed':passed,'checks':checks,'failed_checks':[k for k,v in checks.items() if not v],
            'meaning':'One declared named-joint reference on the existing mechanical mannequin; not general balance, human anatomy or unrestricted choreography'}
