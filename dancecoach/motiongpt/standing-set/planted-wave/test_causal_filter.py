"""Compare raw and three-frame trailing median joint tracks against unfiltered references."""
import json

import numpy as np
from count_observed_waves import here, count

from wave_timing_rules import trailing_median

def compare(observed, reference):
    a = np.asarray(observed['crossings'])
    b = np.asarray(reference['crossings'])
    paired = [r['crossing_s'] for r in observed['repetitions']]
    ref_pairs = [r['crossing_s'] for r in reference['repetitions']]
    complete = len(a)==len(b) and len(paired)==len(ref_pairs)
    result = dict(crossings_s=a.tolist(),paired_crossings_s=paired,
                  count_and_timing_pass=False)
    if complete:
        delta = np.rint(1000*(a-b)).astype(int)
        paired_delta = np.rint(1000*(np.array(paired)-np.array(ref_pairs))).astype(int)
        result.update(crossing_errors_ms=delta.tolist(),paired_errors_ms=paired_delta.tolist(),
                      count_and_timing_pass=bool(abs(delta).max()<=100 and abs(paired_delta).max()<=100))
    return result

trials = {
    'half-speed': next((here/'composed-half-speed').glob('*body1.1*')),
    'bank714': next((here.parent/'frozen-bank-01/right-wave-261125714').glob('*d675-arm-gravity*thigh1.1*quadratic-lean'))
}
rows = []
for name,trial in trials.items():
    rig = json.loads((trial/'report.json').read_text())
    with np.load(trial/'motion.npz') as data:
        truth = data['positions_y_up'][:,[16,17,19,21],:][:,:,[0,2,1]].copy()
        truth[:,:,1]*=-1
    scenes = ['mesh-gray','mesh-black'] if name=='half-speed' else ['bank714-gray','bank714-scaled','bank714-detector','bank714-padded']
    for scene in scenes:
        for pair in ('original','varied'):
            file = here/'arm-heatmap-transfer'/scene/'background-weights'/f'{pair}-arm-flow.npz'
            with np.load(file) as data:
                xyz = data['xyz']
            filtered = trailing_median(xyz)
            for threshold,scale in [('fixed',1.),('size-normalized',rig['body_scale']*rig['arm_ratio'])]:
                reference = count(truth/scale)
                rows.append(dict(performance=name,scene=scene,models=pair,threshold=threshold,excursion_m=.08*scale,
                                 reference_crossings_s=reference['crossings'],raw=compare(count(xyz/scale),reference),
                                 median=compare(count(filtered/scale),reference)))
report=dict(method='Three-frame coordinatewise trailing median on consecutive measured joints. Keep raw measurements during warmup. No gap filling. The existing offline counter estimates its shoulder axis over the clip.',
            timing_screen='All reference crossings and their repetition pairings present, with each within 100 ms. Development comparison on two known synthetic performances.',
            rows=rows)
(here.parents[2]/'site/6/wave-filter-comparison.json').write_text(json.dumps(report,indent=2)+'\n')
for r in rows:
    print(r['scene'],r['models'],r['threshold'],r['raw']['count_and_timing_pass'],r['median']['count_and_timing_pass'],r['median']['crossings_s'])
