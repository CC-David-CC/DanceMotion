"""Compare registered ankle and ankle-to-toe targets on the same fresh, powered forward lifts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from dip_guided_balance import read
from dip_shift_roll import run
from omni_replay_guides import digest


def evaluate(job):
    row,protocol,mode=job
    out=run((row,protocol),swing_target=mode)
    out['swing_target']=mode
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('comparison',type=Path)
    parser.add_argument('protocol',type=Path)
    args=parser.parse_args()
    cases=[r for r in read(args.comparison)['rows'] if r['planner']=='fresh' and 'native' in r]
    assert len(cases)==3 and all(r['qualified_start'] for r in cases)
    jobs=[(r,read(args.protocol),mode) for r in cases for mode in ('registered-ankle','registered-shoe')]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(evaluate,jobs))
    (args.comparison.parent/'registered-shoe-results.json').write_text(json.dumps(dict(control_sha256=digest(args.comparison),
            protocol_sha256=digest(args.protocol),rows=rows),indent=2)+'\n')
