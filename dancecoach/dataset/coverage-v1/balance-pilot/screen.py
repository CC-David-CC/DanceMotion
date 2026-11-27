"""Screen balance prompts against the existing absolute and size-normalized source gates."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
BALANCE = HERE.parents[2]/'motiongpt/standing-set/one-leg-balance'
sys.path.insert(0,str(BALANCE))
from score import longest, screen
from screen_archive import measure


def evaluate(folder, stance):
    info=json.loads((folder/'generation.json').read_text())
    side=int(stance=='right')
    case=dict(stance=stance,seed=info['seed'],prompt=info['prompt'])
    base=screen(folder,case)
    with np.load(folder/'motion.npz') as data:
        xyz=data['positions_y_up']
    normalized=measure(xyz,info['fps'],side)
    rise=(xyz[:,[8-side,11-side],1]-xyz[0,[8-side,11-side],1]).min(axis=1)
    foot=xyz[:,[7+side,10+side]][:,:,[0,2]]
    drift=np.linalg.norm(foot-foot[0],axis=-1).max(axis=1)
    times=np.arange(len(xyz))/info['fps']
    span=round(2*info['fps'])+1
    best=None
    if len(times)>=span:
        # Among all full two-second lifts, find the one with least displacement
        # of either stance marker from its original floor position.
        lifted=np.lib.stride_tricks.sliding_window_view(rise,span).min(axis=1)>=.03
        starts=np.flatnonzero(lifted)
        if len(starts):
            peaks=np.lib.stride_tricks.sliding_window_view(drift,span).max(axis=1)
            i=int(starts[peaks[starts].argmin()])
            best=dict(interval_s=times[[i,i+span-1]].tolist(),maximum_stance_travel_m=float(peaks[i]))
    return dict(path=str(folder.relative_to(HERE)),seed=info['seed'],prompt=info['prompt'],
                pose_sha256=hashlib.sha256(xyz.tobytes()).hexdigest(),absolute=base,normalized=normalized,
                lift_without_stance_constraint=longest(times,rise>=.03),best_two_second_lift=best,
                passes_both=base['source_pass'] and normalized['candidate'])


def main():
    rows=[evaluate(p.parent,p.parents[1].name.split('-')[0])
          for p in sorted((HERE/'sources').glob('*/*/generation.json'))]
    prompts=json.loads((HERE/'prompts.json').read_text())
    expected={f'Generate motion: {phrase}' for phrases in prompts.values() for phrase in phrases}
    assert {r['prompt'] for r in rows}==expected and all(sum(r['prompt']==p for r in rows)==48 for p in expected)
    diagnostics=[]
    for side in ('left','right'):
        subset=[r for r in rows if r['absolute']['stance']==side]
        # Prefer a passing, returned hold. Otherwise keep a near miss as a control.
        def priority(r):
            lift=r['best_two_second_lift']
            return (r['passes_both'],r['absolute']['source_pass'],lift is not None and r['absolute']['returned'],
                    r['absolute']['hold']['duration_s'],r['absolute']['returned'],lift is not None,
                    -lift['maximum_stance_travel_m'] if lift else r['lift_without_stance_constraint']['duration_s'])
        diagnostics.append(max(subset,key=priority)['path'])
    report=dict(proposals=len(rows),distinct_poses=len({r['pose_sha256'] for r in rows}),
                absolute_pass=sum(r['absolute']['source_pass'] for r in rows),
                normalized_pass=sum(r['normalized']['candidate'] for r in rows),
                passes_both=sum(r['passes_both'] for r in rows),replay_sources=diagnostics,rows=rows)
    (HERE/'source-screen.json').write_text(json.dumps(report,indent=2)+'\n')
    print({k:v for k,v in report.items() if k!='rows'})


if __name__=='__main__':
    main()
