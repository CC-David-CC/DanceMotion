"""Apply a saved wrist regressor to one frozen MediaPipe pixel-space pose at a time."""
import argparse
import json
from pathlib import Path

import numpy as np

SIDES = ('left', 'right')
JOINTS = tuple(side+'_'+joint for joint in ('shoulder','elbow','wrist','hip','knee','ankle') for side in SIDES)


def features(pose):
    shoulders = [pose[s+'_shoulder'] for s in SIDES if s+'_shoulder' in pose]
    hips = [pose[s+'_hip'] for s in SIDES if s+'_hip' in pose]
    if len(shoulders)+len(hips)<3:
        return None
    center = np.mean(shoulders,axis=0)
    scale = max(1.,np.linalg.norm(center-np.mean(hips,axis=0)))
    values = [1.]
    for joint in JOINTS:
        if joint in pose:
            values.extend([*((pose[joint]-center)/scale),1.])
        else:
            values.extend([0.,0.,0.])
    return np.array(values),center,scale


def predict(pose,weights):
    inputs = features(pose)
    result = dict(pose)
    if inputs is None:
        return result
    values,center,scale = inputs
    for i,side in enumerate(SIDES):
        name=side+'_wrist'
        if name in pose:
            result[name]=(center+scale*(values@weights[i])).tolist()
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights',type=Path)
    parser.add_argument('pose',type=Path,help='JSON object mapping joint names to [x,y] pixels')
    args=parser.parse_args()
    with np.load(args.weights) as bundle:
        print(json.dumps(predict(json.loads(args.pose.read_text()),bundle['weights'])))
