"""Measure how much distinct admitted takes actually move differently on each body's camera clock."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from dip_guided_balance import read
from omni_alignment import HERE
from omni_replay_guides import digest


def compare(comparison):
    by_clip={}
    for row in read(comparison):
        n=row['native']
        if n['original_pass']:
            by_clip.setdefault(n['source'],{})[n['build']]=n
    builds=['mri-small','mri-baseline','mri-large']
    clips=sorted(k for k,group in by_clip.items() if set(group)==set(builds))
    pairs=[]
    for build in builds:
        motions={}
        for clip in clips:
            n=by_clip[clip][build]
            trial=HERE/n['trial']
            assert digest(trial/'native-poses.npz')==n['native_trajectory_sha256']
            assert digest(HERE/clip/'motion.npz')==n['original_sha256']
            with np.load(trial/'trajectory.npz') as trace:
                motions[clip]=[trace[k] for k in ('time_s','landmarks','generated','actual')]
        for a,b in combinations(clips,2):
            t,names,source,actual=motions[a]
            other_t,other_names,other_source,other_actual=motions[b]
            np.testing.assert_array_equal(t,other_t)
            np.testing.assert_array_equal(names,other_names)
            def metrics(delta):
                mm=1000*np.linalg.norm(delta,axis=2)
                k,j=np.unravel_index(mm.argmax(),mm.shape)
                return dict(rms_mm=float(np.sqrt(np.mean(mm**2))),peak_mm=float(mm[k,j]),
                            peak_joint=str(names[j]),time_s=float(t[k]))
            pairs.append(dict(build=build,clip_a=a,clip_b=b,instants=len(t),
                              generated=metrics(source-other_source),physical=metrics(actual-other_actual)))
    if not pairs:
        raise ValueError('Need two fully admitted takes on the same three bodies')
    report=dict(comparison_sha256=digest(comparison),distinct_sources=len(clips),pairs=pairs,
                method='Absolute world-space differences on the common 50 Hz exposure clock with both original registrations.')
    comparison.with_name('within-family-diversity.json').write_text(json.dumps(report,indent=2)+'\n')
    print([(key,max(r[key]['rms_mm'] for r in pairs),max(r[key]['peak_mm'] for r in pairs))
           for key in ('generated','physical')])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('comparison',type=Path)
    compare(p.parse_args().comparison)
