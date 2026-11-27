"""Reconcile directional requests, joint-distance exclusions and measured controller outcomes."""
import argparse
import json
from pathlib import Path

from dip_guided_balance import read
from dip_tracking_diagnosis import diagnose
from omni_alignment import HERE
from omni_replay_guides import digest


def collect(folder):
    queue=read(folder/'native-queue.json')
    study=read(folder/'direction-physics.json')
    assert study['screen_sha256']==queue['source_screens_sha256']==digest(folder/'direction-screens.json')
    needed={(source['source'],build) for source in read(folder/'direction-screens.json')['rows']
            if source['candidate'] for build in queue['rigs']}
    rules={(r['source'],r['build']):r for r in read(folder/'reach-bounds.json')}
    actual={}
    for r in study['rows']:
        key=(r['source'],r['build'])
        assert key in needed and key not in actual
        assert digest(HERE/r['source']/'motion.npz')==r['source_sha256']
        assert r['rig_sha256']==queue['rigs'][r['build']]
        n=r.get('native')
        row=dict(source=r['source'],build=r['build'],direction=r['direction'],
                 lower_mm=rules[key]['strongest']['lower_mm'],direction_pass=r['direction_pass'],admitted=r['admitted'])
        if n:
            assert n['native_states']==20001 and n['original_sha256']==r['source_sha256']
            trial=HERE/n['trial']
            assert digest(trial/'native-poses.npz')==n['native_trajectory_sha256']
            assert digest(trial/'plan.npz')==n['plan_sha256']
            assert r['admitted']==(r['direction_pass'] and n['original_pass'])
            row.update(action=n['action_pass'],limits_and_collision=n['first_pose_violation'] is None and
                       max(n['max_floor_indentation_mm'],n['max_body_overlap_mm'])<=1,
                       target_to_plan_mm=10*n['max_edit_cm'],plan_to_actual_mm=10*n['max_plan_error_cm'],
                       target_to_actual_mm=10*n['max_source_error_cm'],final_mm=10*n['final_source_error_cm'],
                       first_violation=n['first_pose_violation'],trial=n['trial'],native_sha256=n['native_trajectory_sha256'])
        else:
            row['refusal']=r['rejection']
        actual[key]=row
    assert actual.keys()==needed and len(actual)==queue['expected_trials']
    summaries=[]
    for direction in ('forward','outward'):
        rows=[r for r in actual.values() if r['direction']==direction]
        simulated=[r for r in rows if 'trial' in r]
        sources=sorted({r['source'] for r in rows})
        survivors=[s for s in sources if all(r['lower_mm']<10 for r in rows if r['source']==s)]
        rankings=[]
        for s in survivors:
            cases=[r for r in simulated if r['source']==s]
            if len(cases)==len(queue['rigs']):
                rankings.append(dict(source=s,rigs_with_action_and_direction=sum(r['action'] and r['direction_pass'] for r in cases),
                                     worst_peak_source_mm=max(r['target_to_actual_mm'] for r in cases)))
        rankings.sort(key=lambda r:(-r['rigs_with_action_and_direction'],r['worst_peak_source_mm']))
        summaries.append(dict(direction=direction,source_clips=len(sources),possible_across_all_rigs=len(survivors),
                              native_runs=len(simulated),refusals=len(rows)-len(simulated),action=sum(r['action'] for r in simulated),
                              action_and_direction=sum(r['action'] and r['direction_pass'] for r in simulated),
                              geometry_and_action=sum(r['limits_and_collision'] and r['action'] for r in simulated),
                              all_pass=sum(r['admitted'] for r in rows),
                              plans_over_10mm=sum(r['target_to_plan_mm']>=10 for r in simulated),
                              motor_execution_over_10mm=sum(r['plan_to_actual_mm']>=10 for r in simulated),
                              controller_diagnosis_order=rankings))
    (folder/'joint-results.json').write_text(json.dumps(dict(native_queue_sha256=digest(folder/'native-queue.json'),
             native_results_sha256=digest(folder/'direction-physics.json'),reach_sha256=digest(folder/'reach-bounds.json'),
             summaries=summaries,rows=list(actual.values())),indent=2)+'\n')
    choices={s['controller_diagnosis_order'][0]['source'] for s in summaries if s['controller_diagnosis_order']}
    diagnoses=[dict(source=r['source'],direction=r['direction'],**diagnose(r)) for r in study['rows']
               if r['source'] in choices and 'native' in r]
    (folder/'selected-tracking.json').write_text(json.dumps(diagnoses,indent=2)+'\n')
    print([{k:v for k,v in r.items() if k!='controller_diagnosis_order'} for r in summaries])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    collect(p.parse_args().folder)
