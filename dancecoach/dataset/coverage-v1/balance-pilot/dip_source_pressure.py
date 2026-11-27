"""Test source-derived pressure against the completed absolute-position fits."""
from concurrent.futures import ProcessPoolExecutor
import json

from dip_absolute import HERE, MODE, actuate, audit, prepare

BANK=HERE/'dip-physics-180'


def compare(previous):
    old=previous['absolute']
    base=(HERE/old['trial']).parent
    plan='pressure-transfer-absolute-source-pressure'
    prepare(base/'loaded-equilibrium/report.json',True,True,True,absolute_target=True,follow_pressure=True)
    actuate(base/plan,execute=True,load_share=True,sigma=1.5,correct=True,settle_end=True,
            return_to_stance=False,end_equilibrium=False,terminal_effort=True)
    row=audit(base/(MODE.replace('pressure-transfer',plan)+'-terminal-effort'))
    assert old['original_sha256']==row['original_sha256'] and old['physics_sha256']==row['physics_sha256']
    return dict(control=old,source_pressure=row)


if __name__=='__main__':
    inputs=json.loads((BANK/'absolute-reference.json').read_text())
    with ProcessPoolExecutor(max_workers=6) as pool:
        pairs=list(pool.map(compare,inputs))
    (BANK/'source-pressure.json').write_text(json.dumps(pairs,indent=2)+'\n')
