"""Independently repeat a checked family at the native timestep and halve the step on its worst take."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

from dip_balance_budget import check
from dip_direction_physics import measure_direction
from dip_guided_balance import read
from dip_refine_balance import repeat
from omni_alignment import HERE
from omni_replay_guides import digest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('comparison',type=Path)
    p.add_argument('protocol',type=Path)
    a=p.parse_args()
    rows=read(a.comparison)
    assert all(r['direction_pass'] and r['native']['action_pass'] for r in rows)
    with ProcessPoolExecutor(max_workers=3) as workers:
        budgets=list(workers.map(partial(check,contact_valid_trial=True),rows))
    worst=max(rows,key=lambda r:r['native']['max_source_error_cm'])
    finer=repeat((worst,250,None))
    rig=Path(read(HERE/finer['native']['trial']/'report.json')['rig'])
    measure_direction(finer,'forward',rig,read(a.protocol))
    out=dict(comparison_sha256=digest(a.comparison),budgets=budgets,half_step=finer)
    a.comparison.with_stem(a.comparison.stem+'-conservation').write_text(json.dumps(out,indent=2)+'\n')
