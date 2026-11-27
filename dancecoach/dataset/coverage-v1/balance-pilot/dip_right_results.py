"""Index the matched right-foot generation experiments, complete trials and individual exclusions."""
import json
from pathlib import Path

from dip_guided_balance import read
from omni_alignment import HERE
from omni_replay_guides import digest


def collect(folder):
    protocol=read(folder/'protocol.json')
    study=[]
    for bank in sorted(HERE.glob('dip-prompt-*')):
        request=read(bank/'request.json')
        if request['seed']!=protocol['seed'] or request['prompt']!=protocol['prompt']:
            continue
        if 'family_reference_sha256' in request:
            continue  # Later multi-rig feedback experiments have a separate comparison.
        replay=read(bank/'model-replay.json')
        screen=read(bank/'screen.json')
        guides=read(bank/'right-guide-check.json')
        assert guides['request_sha256']==digest(bank/'request.json')
        sha={Path(r['clip']).name:r['sha256'] for r in replay['rows']}
        assert sha=={r['clip']:r['motion_sha256'] for r in guides['rows']}
        assert sha=={Path(r['path']).name:r['absolute']['sha256'] for r in screen['rows']}
        recorded={r['source']:r['recorded_peak']['mm'] for r in read(folder/'guide-replay-audit.json')['rows']}
        clips=[]
        for r in guides['rows']:
            clip=r['clip']
            source=(bank/'right-stance'/clip).relative_to(HERE)
            assert digest(HERE/source/'motion.npz')==sha[clip]
            clips.append(dict(clip=clip,passed_source=str(source) in screen['candidates'],
                              generator_guide_peak_mm=r['peak_mm'],recorded_guide_peak_mm=recorded[str(source)]))
        native=[]
        for file in sorted((bank/'physics').rglob('decision.json')):
            decision=read(file)
            n=decision.get('native')
            if n:
                trial=HERE/n['trial']
                assert digest(trial/'native-poses.npz')==n['native_trajectory_sha256']
                assert digest(trial/'plan.npz')==n['plan_sha256'] and n['steps']==20000
                assert n['original_sha256']==sha[Path(n['source']).name]
                native.append(dict(decision=str(file.relative_to(HERE)),build=n['build'],clip=Path(n['source']).name,
                                method=trial.name,action_pass=n['action_pass'],full_pass=n['original_pass'],
                                peak_mm=10*n['max_source_error_cm'],final_mm=10*n['final_source_error_cm'],
                                floor_mm=n['max_floor_indentation_mm'],upright_clear_hold_s=n['upright_clear_hold_s'],
                                first_violation=n['first_pose_violation']))
            else:
                assert decision['rejection']
                native.append(dict(decision=str(file.relative_to(HERE)),build=decision['build'],
                                   clip=Path(decision['source']).name,method=file.parent.name,
                                   rejection=decision['rejection'],full_pass=False))
        study.append(dict(bank=bank.name,prefix_stance=request.get('prefix_stance','left'),
                          rig_guided=bool(request.get('rig_reference_sha256')),joint_updates=request.get('joint_updates',0),
                          raw_hold_objective=request.get('source_hold_objective'),model_sha256=replay['checkpoint_sha256'],
                          replay_blocks=replay['blocks'],replay_difference_m=replay['max_joint_difference_m'],
                          clips=clips,native=native))
    assert len(study)==5 and len({s['model_sha256'] for s in study})==1
    assert all(len(s['clips'])==protocol['samples'] for s in study)
    study.sort(key=lambda s:(s['prefix_stance']=='right',s['rig_guided'],bool(s['joint_updates']),bool(s['raw_hold_objective'])))
    (folder/'results.json').write_text(json.dumps(dict(protocol_sha256=digest(folder/'protocol.json'),banks=study),indent=2)+'\n')
    for s in study:
        print(s['bank'],sum(r['passed_source'] for r in s['clips']),len(s['native']),sum(r['full_pass'] for r in s['native']))


if __name__=='__main__':
    collect(HERE/'right-transfer-261140081')
