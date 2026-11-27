"""Check selective wrist-height decisions against world-space measurements."""
import json
import numpy as np
from bilateral_tracker import folder, root, views, truth

source = folder/'normalized/mixed-builds/arm-regions'
out = source/'height-check'
margin = 0.10


def normalized_height(points, vertical):
    """Signed wrist minus shoulder height in median same-side arm lengths."""
    lengths = np.linalg.norm(np.diff(points, axis=1), axis=-1).sum(axis=1)
    valid = np.isfinite(lengths) & (lengths > 0)
    if not valid.any():
        return np.full(len(points), np.nan)
    return (points[:,2,vertical]-points[:,0,vertical]) / np.median(lengths[valid])


def classify(xyz, pixels, part):
    heights = [normalized_height(xyz[:,part],2)]
    heights.extend(-normalized_height(pixels[v][:,part],1) for v in views)
    h = np.stack(heights,axis=1)
    decision = np.zeros(len(h),np.int8)
    decision[(h > margin).all(1)] = 1
    decision[(h < -margin).all(1)] = -1
    return decision, h


def score(decision, actual):
    answered = decision != 0
    return dict(frames=len(decision), answered=int(answered.sum()),
                correct=int(((decision==actual)&answered).sum()),
                false_above=int(((decision==1)&(actual==-1)).sum()),
                false_below=int(((decision==-1)&(actual==1)).sum()))


def main():
    out.mkdir(exist_ok=True)
    runs = json.loads((source/'results.json').read_text())
    report = dict(margin_arm_lengths=margin, columns=['3d','front','oblique'],
                  weights_sha256=runs['weights_sha256'], trials={})
    for name,row in runs['trials'].items():
        record = {}
        predictions = {}
        with np.load(source/row['prediction']) as data:
            for side,part in [('left',slice(0,3)),('right',slice(3,6))]:
                d,h = classify(data['xyz'],data,part)
                predictions[side+'_decision'] = d
                predictions[side+'_heights'] = h
        artifact = out/(name+'.npz')
        np.savez_compressed(artifact,**predictions)
        # Score the saved decisions only after closing the prediction file.
        ref = truth(root/row['trial'])
        with np.load(artifact) as saved:
            for side,part in [('left',slice(0,3)),('right',slice(3,6))]:
                actual = np.where(normalized_height(ref[:,part],2)>0,1,-1)
                h = saved[side+'_heights']
                record[side] = dict(selective=score(saved[side+'_decision'],actual),
                                    world_only=score(np.where(h[:,0]>0,1,-1),actual))
        report['trials'][name]=record
    (out/'results.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
