"""Compare a verified loaded shoe installation with each directional clip's own initial shoe attitude."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from dip_direction_physics import measure_direction
from dip_guided_balance import read
from dip_physics import qualified_rigs, simulate
from omni_alignment import HERE
from omni_replay_guides import digest


def run(job):
    src,direction,build,rig,donor,protocol=job
    dest=src.parents[1]/'qualified-shoe-template'
    try:
        row=simulate((dest,build,rig,src),check_start=True,support_template=donor)
    except np.linalg.LinAlgError as exc:
        row=dict(source=str(src.relative_to(HERE)),build=build,source_sha256=digest(src/'motion.npz'),
                 rig_sha256=digest(rig/'actuated_model.xml'),rejection=str(exc))
    measure_direction(row,direction,rig,protocol)
    (dest/build/src.name/'direction-decision.json').write_text(json.dumps(row,indent=2)+'\n')
    return row


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('matrix',type=Path)
    args=parser.parse_args()
    folder=args.folder.resolve()
    inputs=read(folder/'comparison-inputs.json')
    assert digest(args.matrix)==inputs['matrix_sha256']
    protocol=read(folder/'protocol.json')
    assert digest(folder/'protocol.json')==inputs['protocol_sha256']
    rigs=qualified_rigs(args.matrix)
    # The first qualifying take shared by all sizes supplies only the two ankle heights,
    # inclinations and toe angles at the initial instant of the static fit.
    donors={}
    for r in read(args.matrix):
        n=r['native']
        if n['original_pass']:
            donors.setdefault(n['source'],{})[n['build']]=n
    source=min(k for k,by_rig in donors.items() if by_rig.keys()==rigs.keys())
    jobs=[(HERE/r['updated'],r['direction'],b,rig,donors[source][b],protocol) for r in inputs['selected'] for b,rig in rigs.items()]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(run,jobs))
    out=dict(selection_sha256=digest(folder/'comparison-inputs.json'),donor=source,results=rows)
    (folder/'shoe-template-results.json').write_text(json.dumps(out,indent=2)+'\n')
