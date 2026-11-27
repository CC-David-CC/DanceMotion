"""Compare 3x3 tracked interior torso points with current-frame pose estimates."""
from collections import Counter
import json

import cv2
import numpy as np
from check_held_torso_flow import extract, image, key, original, out, read, recovered

# Bilinear coordinates in the shoulder/hip quadrilateral.
weights = np.float32([[(1-u)*(1-v), u*(1-v), (1-u)*v, u*v]
                      for v in (.2, .5, .8) for u in (.2, .5, .8)])


def freeze():
    tracks = {}
    decisions = []
    for item in read(out/'boxes.json'):
        case, view, tick = key(item)
        donor = case, view, item['donor_tick']
        if donor not in tracks:
            corners, usable = extract(original[donor])
            tracks[donor] = donor[2], weights @ corners, np.full(9, usable.all())
        previous, points, good = tracks[donor]
        assert tick == previous + 1
        before, after = image(case, view, previous), image(case, view, tick)
        dest, forward, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None)
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(after, before, dest, None)
        good = good & forward.ravel().astype(bool) & reverse.ravel().astype(bool)
        good &= np.linalg.norm(back-points, axis=1) <= 1
        tracks[donor] = tick, dest, good
        observed, visible = extract(recovered[key(item)])
        matches = good & visible.all() & (np.linalg.norm(dest-weights@observed, axis=1) <= 3)
        decisions.append(dict(case=case, view=view, tick=tick, donor_tick=donor[2],
                              usable=int(good.sum()), matches=int(matches.sum()),
                              supported=bool(matches.sum() >= 6)))
    return decisions


if __name__ == '__main__':
    path = out/'interior-decisions.json'
    path.write_text(json.dumps(freeze(), indent=2)+'\n')
    truth = {key(r): r['outcome'] for r in read(out/'identity-scores.json')}
    baseline = {key(r): r['flow']['supported'] for r in read(out/'flow-decisions.json')}
    decisions = read(path)
    assert set(truth) == set(baseline) == {key(r) for r in decisions}
    comparison = Counter((baseline[key(r)], r['supported'], truth[key(r)]) for r in decisions)
    result = [dict(corner_support=c, interior_support=i, identity=k, frames=n)
              for (c,i,k),n in sorted(comparison.items())]
    (out/'interior-evaluation.json').write_text(json.dumps(result, indent=2)+'\n')
    print(result)
