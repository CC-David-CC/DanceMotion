"""Repeat the completed left-stance controller experiment on an existing right-stance source."""
from concurrent.futures import ProcessPoolExecutor
import json
import os

import contact_inverse
import equilibrium_stance
import support_transfer
from omni_alignment import HERE
from stance_reach import BASE
from verify_support_transfer import MODE,audit

ROOT=HERE/'omni-trunk-physics/right-transfer-replication'


def test(p):
    # Reuse the measured source-specific starting holds, retaining their provenance.
    folder=ROOT/p.parents[1].name/p.parent.name
    folder.mkdir(parents=True,exist_ok=True)
    level=folder/'level'
    if not level.exists():
        level.symlink_to(os.path.relpath(p.parent,folder),target_is_directory=True)
    start_info=equilibrium_stance.replay(level/'report.json',loaded_shoes=True,level_start=False)
    try:
        support_transfer.replay(folder/'loaded-equilibrium/report.json',bounded=True,clearance=True,pressure_shaped=True)
    except support_transfer.MissingSupportPolygon as exc:
        return dict(start=start_info, rejection=str(exc))
    contact_inverse.replay(folder/'pressure-transfer',execute=True,load_share=True,sigma=1.5,correct=True,
                           settle_end=True,return_to_stance=False,end_equilibrium=False)
    return dict(start=start_info,native=audit(folder/MODE))


if __name__=='__main__':
    jobs=sorted(BASE.glob('mri-*/*23-right-stance/report.json'))
    assert len(jobs)==3
    with ProcessPoolExecutor(max_workers=3) as pool:
        result=list(pool.map(test,jobs))
    (ROOT/'verified.json').write_text(json.dumps(result,indent=2)+'\n')
