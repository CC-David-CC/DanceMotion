"""Predict shoulder and wrist pixels in the paired 320x320 DanceCoach renders."""
import argparse
import subprocess
import numpy as np


def features(video):
    raw = subprocess.check_output(['ffmpeg','-v','error','-i',str(video),'-vf','scale=80:40:flags=area','-pix_fmt','rgb24','-f','rawvideo','-'])
    return np.frombuffer(raw, np.uint8).reshape(-1, 80*40*3).astype(float)/255


def predict(video, weights):
    with np.load(weights) as model:
        x = features(video) - model['mean']
        return (x @ model['coef'] + model['intercept']).reshape(-1,2,4,2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('video','weights','output'):
        parser.add_argument(name)
    args = parser.parse_args()
    np.save(args.output, predict(args.video, args.weights))
