"""Measure per-camera and subset coverage on the clean native exposures in the DART supplement."""
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def count_views(capture):
    root=(HERE/capture['inventory']).parent
    cams=capture['cameras']
    counts=Counter()
    per_camera=Counter()
    total=0
    blocked=0
    outside=0
    for room in capture['rooms']:
        with np.load(root/room/'joint-view-labels.npz') as labels:
            assert labels['cameras'].tolist()==cams
            hit=labels['first_surface_class']
            domain=labels['in_frame'] & labels['within_clip']
            assert np.array_equal(~domain,hit==0)
            # Includes points behind another part of the same body. Retain the
            # first-surface distinction instead of inferring anatomical visibility.
            possible=domain & ((hit==1) | (hit==2))
            blocked+=int((hit==4).sum())
            outside+=int((~domain).sum())
        total+=len(hit)*hit.shape[2]
        for i,cam in enumerate(cams):
            per_camera[cam]+=int(possible[:,i].sum())
        for n in (1,2,4,8):
            for ids in combinations(range(len(cams)),n):
                counts[ids]+=int(possible[:,ids].any(axis=1).sum())
    return counts,per_camera,total,blocked,outside


def main():
    captures=json.loads((HERE/'dart-basic-evidence.json').read_text())['captures']
    cams=captures[0]['cameras']
    counts,per=Counter(),Counter()
    total=obstructed=outside=0
    for capture in captures:
        assert capture['cameras']==cams
        c,p,t,o,f=count_views(capture)
        counts.update(c)
        per.update(p)
        total+=t
        obstructed+=o
        outside+=f
    subsets={}
    for n in (1,2,4,8):
        vals=[v for k,v in counts.items() if len(k)==n]
        subsets[n]=dict(subsets=len(vals),minimum_fraction=min(vals)/total,mean_fraction=float(np.mean(vals))/total,
                        maximum_fraction=max(vals)/total)
    record=dict(captures=len(captures),landmark_times=total,projected_observations=total*len(cams),
                blocked_by_environment=obstructed,outside_camera_domain=outside,
                measure='Fraction of landmark-times with at least one in-frame ray hitting the dancer first or reaching the target. A same-person hit can conceal the joint.',
                per_camera={k:v/total for k,v in per.items()},by_subset_size=subsets,
                subsets=[dict(cameras=[cams[i] for i in k],covered_landmark_times=v) for k,v in counts.items()])
    (HERE/'dart-view-coverage.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':
    main()
