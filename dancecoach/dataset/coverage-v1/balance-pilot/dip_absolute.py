"""Repeat each prepared balance fit against absolute registered source joints."""
from concurrent.futures import ProcessPoolExecutor
import json

from contact_inverse import replay as actuate
from omni_alignment import HERE
from support_transfer import replay as prepare, MissingSupportPolygon
from verify_support_transfer import MODE, audit


def compare(path):
    try:
        prepare(path,bounded=True,clearance=True,pressure_shaped=True,absolute_target=True)
    except MissingSupportPolygon as exc:
        return dict(build=path.parents[2].name,reason=str(exc))
    base=path.parents[1]
    actuate(base/'pressure-transfer-absolute',execute=True,load_share=True,sigma=1.5,correct=True,
            settle_end=True,return_to_stance=False,end_equilibrium=False,terminal_effort=True)
    old=audit(base/(MODE+'-terminal-effort'))
    new=audit(base/(MODE.replace('pressure-transfer','pressure-transfer-absolute')+'-terminal-effort'))
    assert (old['original_sha256'],old['physics_sha256'])==(new['original_sha256'],new['physics_sha256'])
    return dict(previous=old,absolute=new)


if __name__=='__main__':
    bank=HERE/'dip-physics-180'
    jobs=sorted(bank.glob('mri-*/*/loaded-equilibrium/report.json'))
    assert len(jobs)==6
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows=list(pool.map(compare,jobs))
    (bank/'absolute-reference.json').write_text(json.dumps(rows,indent=2)+'\n')
