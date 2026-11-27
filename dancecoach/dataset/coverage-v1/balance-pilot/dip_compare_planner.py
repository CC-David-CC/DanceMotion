"""Use identical accepted source clips and initial installations to compare balance plan choices."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from contact_inverse import MissingTerminalEquilibrium, replay as actuate
from omni_alignment import HERE
from support_transfer import MissingSupportPolygon, replay as prepare
from verify_support_transfer import MODE, audit


def compare(job):
    bank, old, pelvis=job
    case=bank/'physics'/old['build']/Path(old['source']).name
    static=case/'loaded-equilibrium/report.json'
    plan='pressure-transfer-absolute-source-pressure'+('-pelvis-orientation' if pelvis else '')
    result=dict(build=old['build'],source=old['source'],rig_sha256=old['rig_sha256'],source_sha256=old['source_sha256'],
                planner=plan,installed_pose=str(static.relative_to(HERE)),control=old.get('native'))
    try:
        prepare(static,True,True,True,absolute_target=True,follow_pressure=True,follow_pelvis=pelvis)
        actuate(case/plan,execute=True,load_share=True,sigma=1.5,correct=True,settle_end=True,
                return_to_stance=False,end_equilibrium=False,terminal_effort=True)
        trial=case/(MODE.replace('pressure-transfer',plan)+'-terminal-effort')
        result['native']=audit(trial)
        assert result['native']['original_sha256']==old['source_sha256'] and result['native']['physics_sha256']==old['rig_sha256']
        if old.get('native'):
            assert result['native']['native_states']==old['native']['native_states']
        else:
            assert result['native']['native_states']==result['native']['steps']+1
    except (MissingSupportPolygon,MissingTerminalEquilibrium) as exc:
        result['rejection']=str(exc)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bank',type=Path)
    bank=p.parse_args().bank.resolve()
    controls=json.loads((bank/'physics/verification.json').read_text())
    assert len(controls)==3 and len({r['source'] for r in controls})==1
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows=list(pool.map(compare,[(bank,r,pelvis) for r in controls for pelvis in (False,True)]))
    (bank/'physics/source-planner-comparison.json').write_text(json.dumps(rows,indent=2)+'\n')
    print([(r['build'],r['planner'],r.get('native',{}).get('max_source_error_cm'),r.get('rejection')) for r in rows])
