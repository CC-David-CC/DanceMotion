"""Compare estimated retry-minus-original peaks with possible projected source differences."""
import hashlib
import json
from pathlib import Path

here = Path(__file__).resolve().parent
archive = here/'v2-pair-rehearsals/a71450d2f3c2900c08a1f8f7625d8ce7'


def read(path):
    return json.loads(path.read_text())


source = read(archive/'sampled-rise.json')
review_file = archive/'dancecoach-answer-review.json'
assert hashlib.sha256(review_file.read_bytes()).hexdigest() == source['review_sha256']
criterion = read(review_file)['criterion']
assert criterion['unit'] == 'arm_lengths' and criterion['side'] == 'right'
rows = []
for method in ('live', 'vitpose-full-frame', 'vitpose-detector', 'vitpose-detector-070'):
    predictions = {}
    if method != 'live':
        for r in read(archive/method/'evaluation.json')['rows']:
            predictions[r['case'], r['view'], r['frame']] = r
    for view in ('front','oblique'):
        peaks = {}
        for case in ('original','retry'):
            samples = {}
            for item in source['intervals'][case][view]['rows']:
                frame = item['frame']
                if frame in samples:
                    assert samples[frame] == item
                samples[frame] = item
            estimates = []
            for frame, sample in samples.items():
                outcome = sample if method == 'live' else predictions[case,view,frame]
                assert all(outcome[k] == sample[k] for k in ('source_min','source_max'))
                if outcome['estimate'] is not None:
                    estimates.append(outcome['estimate'])
            peaks[case] = dict(total=len(samples),measured=len(estimates),peak=max(estimates,default=None),
                               low=max(s['source_min'] for s in samples.values()),
                               high=max(s['source_max'] for s in samples.values()))
        first, retry = peaks['original'], peaks['retry']
        low, high = retry['low']-first['high'], retry['high']-first['low']
        delta = error = None
        if first['peak'] is not None and retry['peak'] is not None:
            delta = retry['peak']-first['peak']
            error = [delta-high, delta-low]
        rows.append(dict(view=view,method=method,peaks=peaks,estimated_change=delta,
                         source_change_range=[low,high],signed_error_range=error,
                         all_retained_frames_measured=all(p['total']==p['measured'] for p in peaks.values())))
output = dict(source='One synthetic rehearsal. Each camera is scored in its own projected arm lengths.',
              units='Right wrist height above shoulder divided by projected upper arm plus forearm length.',
              comparison='Maximum estimated height on available frames of retry minus original. Reference uses all retained unique frames, including frames without estimates.',
              review_sha256=source['review_sha256'],calibration_sha256=source['calibration_sha256'],
              scripted_difference_bound=criterion['uncertainty'],rows=rows)
path = here.parents[1]/'site/10/review/retry-difference.json'
path.write_text(json.dumps(output,indent=2)+'\n')
for r in rows:
    print(r['view'],r['method'],r['estimated_change'],r['source_change_range'],r['signed_error_range'])
