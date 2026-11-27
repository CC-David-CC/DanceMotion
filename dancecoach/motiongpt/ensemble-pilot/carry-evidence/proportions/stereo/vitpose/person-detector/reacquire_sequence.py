"""Link fresh RGB poses to the last detected dancer, with a causal short-gap motion model."""
import json
from collections import Counter
import numpy as np
from reacquire_appearance import evaluate, here, key, out, predictions, read


def distance(last, current, displacement):
    points = np.asarray(last['points'])
    other = np.asarray(current['points'])
    usable = (np.asarray(last['scores']) >= .2) & (np.asarray(current['scores']) >= .2)
    usable[:5] = False
    torso = [5, 6, 11, 12]
    if usable.sum() < 6 or usable[torso].sum() < 3:
        return None
    length = np.linalg.norm(points[[5,6]].mean(0) - points[[11,12]].mean(0))
    if length < 5:
        return None
    return float(np.median(np.linalg.norm((other-points-displacement)[usable],axis=1))/length)


def center(pose):
    return np.asarray(pose['points'])[[5,6,11,12]].mean(0)


def freeze(mode):
    use_history = mode != 'static'
    fresh = predictions(here)
    alternatives = predictions(here.parent)
    states = {}
    results = []
    for item in sorted(read(out/'boxes.json'), key=key):
        case, view, tick = key(item)
        donor = case, view, item['donor_tick']
        anchor, = fresh[donor]['poses']
        previous, pose, velocity, streak = states.get(donor, (donor[2],anchor, np.zeros(2),0))
        gap = tick - previous
        candidates = alternatives[key(item)]['poses']
        scores = []
        if gap <= 5 or not use_history:
            for index, candidate in enumerate(candidates):
                displacement = velocity*gap if mode == 'sequence' else 0
                error = distance(pose, candidate, displacement)
                if error is not None:
                    scores.append((error,index))
        scores.sort()
        chosen = None
        if scores and scores[0][0] <= .25 and (len(scores)==1 or scores[1][0]-scores[0][0] >= .1):
            chosen = scores[0][1]
            current = candidates[chosen]
            streak = streak+1 if gap == 1 else 1
            if use_history:
                states[donor] = tick,current,(center(current)-center(pose))/gap,streak
        selected = chosen if not use_history or streak >= 3 else None
        results.append(dict(case=case, view=view, tick=tick, donor_tick=donor[2],
                            last_anchor_tick=previous, scores=scores, provisional=chosen, selected=selected))
    return results


if __name__ == '__main__':
    for mode in ('static','last','sequence'):
        path = out/f'{mode}-pose-decisions.json'
        path.write_text(json.dumps(freeze(mode),indent=2)+'\n')
        evaluated = evaluate(read(path))
        (out/f'{mode}-pose-evaluation.json').write_text(json.dumps(evaluated,indent=2)+'\n')
        print(mode,Counter(r['outcome'] for r in evaluated))
        print([(r['donor_tick'],r['tick'],r['outcome']) for r in evaluated if r['selected'] is not None])
