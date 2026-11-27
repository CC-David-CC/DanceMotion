"""Run the prerecorded right-foot protocol on every source passing both motion screens."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from dip_physics import simulate
from omni_alignment import HERE
from omni_replay_guides import digest


def main(bank, protocol_path):
    protocol = json.loads(protocol_path.read_text())
    request = json.loads((bank/'request.json').read_text())
    verified = json.loads((bank/'model-replay.json').read_text())
    screen = json.loads((bank/'screen.json').read_text())
    for name in ('samples','seed','prompt'):
        assert protocol[name] == request[name]
    assert request['steps'] == protocol['window_updates']
    for key, file in [('guide_sha256','base.npz'),('torso_guide_sha256','calibrated.npz')]:
        assert request[key] == protocol['input_sha256']['dip-feedback-guides/standing-prefix/'+file]
    assert verified['blocks'] == request['samples']*5
    assert verified['max_joint_difference_m'] <= 1e-4
    files = {str((bank/r['clip']).relative_to(HERE)):r['sha256'] for r in verified['rows']}
    assert set(files) == {r['path'] for r in screen['rows']}
    assert len(files) == screen['distinct'] == protocol['samples']
    assert all(digest(HERE/s/'motion.npz')==h for s,h in files.items())
    for file in ['dip_physics.py','verify_support_transfer.py','contact_inverse.py','support_transfer.py',
                 'screen.py','t2m_screen.py','../../../motiongpt/whole_pose_trial.py']:
        assert digest(HERE/file)==protocol['input_sha256'][file]
    output = bank/'physics'
    output.mkdir(exist_ok=True)
    builds = {}
    for row in json.loads((HERE/'dip-prompt-5a0bacb06e4816259c10/physics/qualified-1ms-500us.json').read_text()):
        n = row['native']
        rig = Path(json.loads((HERE/n['trial']/'report.json').read_text())['rig'])
        assert digest(rig/'actuated_model.xml')==n['physics_sha256']
        assert float(ET.parse(rig/'actuated_model.xml').find('option').get('timestep'))==.0005
        builds.setdefault(n['build'],rig)
    assert len(builds)==3
    jobs=[(output,build,rig,HERE/src) for src in screen['candidates'] for build,rig in builds.items()]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(simulate,jobs))
    for row in rows:
        n=row.get('native')
        if n:
            assert files[row['source']]==n['original_sha256'] and n['steps']==20000
    summary=dict(protocol_sha256=digest(protocol_path),proposals=screen['proposals'],source_pass=len(screen['candidates']),
                 physical_trials=len(rows),qualified=sum(r.get('native',{}).get('original_pass',False) for r in rows),
                 rig_sha256={b:digest(p/'actuated_model.xml') for b,p in builds.items()},rows=rows)
    (output/'frozen-right-transfer.json').write_text(json.dumps(summary,indent=2)+'\n')
    print({k:summary[k] for k in ('proposals','source_pass','physical_trials','qualified')})


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('bank',type=Path)
    p.add_argument('protocol',type=Path)
    args=p.parse_args()
    main(args.bank.resolve(),args.protocol)
