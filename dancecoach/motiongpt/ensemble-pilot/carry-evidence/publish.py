"""Export contiguous observer-supported intervals for the Page 7 coach."""
import json
from itertools import groupby
from pathlib import Path

here = Path(__file__).resolve().parent
decisions = json.loads((here / 'travel-decisions.json').read_text())
accepted = {(row['tick'], row['track'], row['front']) for row in decisions if 'all checks' in row['accepted']}
rows = json.loads((here.parent / 'travel/fixed.json').read_text())
supported = sorted((r['track'], r['tick'], r['state']) for r in rows
                   if r['state'] == 'stereo' or (r['tick'], r['track'], r['front']) in accepted)
segments = []
for track, samples in groupby(supported, key=lambda item: item[0]):
    for _, consecutive in groupby(enumerate(samples), key=lambda pair: pair[1][1] - pair[0]):
        events = []
        for state, points in groupby(consecutive, key=lambda pair: pair[1][2]):
            ticks = [row[1] for _, row in points]
            a, b = ticks[0], ticks[-1]
            label = 'two-view torso' if state == 'stereo' else 'fixed torso with moving-camera support'
            events.append(dict(id=f's{track}f{a}', label=label, state=state, first=a, last=b,
                               start_s=a/50, end_s=b/50))
        segments.append(dict(track=track, first=events[0]['first'], last=events[-1]['last'], events=events))
out = here.parents[2] / 'site/7/travel/support.json'
out.write_text(json.dumps(segments, indent=2) + '\n')
