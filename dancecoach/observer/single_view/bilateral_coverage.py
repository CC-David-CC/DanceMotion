"""Train on two heights per side, grouping duplicate generation records by trajectory."""
import json
import numpy as np
from benchmark import folder, root, standing, observations, source_id
from triangulate import reconstruct


def main():
    controller = 'standing-controller-50hz-d450-world-arms2x'
    train = []
    for side in ('raise-left', 'raise-right'):
        low = standing/side/'standing-controller'
        high = standing/('held-out-raises/raise-left' if side == 'raise-left' else side)/controller
        assert source_id(low.parent) == source_id(high.parent)
        train.extend([(root/'site/6'/f'{side}-synchronized.mp4', low), (high/'paired.mp4', high)])
    images, labels = [], []
    for video, trial in train:
        for _, x, y in observations(video, trial):
            images.append(x)
            labels.append(y.reshape(len(y), 8))
    x, y = np.concatenate(images), np.concatenate(labels)
    mean, intercept = x.mean(0), y.mean(0)
    x -= mean
    coef = x.T @ np.linalg.solve(x @ x.T + 0.01*np.eye(len(x)), y-intercept)
    np.savez_compressed(folder/'bilateral-weights.npz', mean=mean, intercept=intercept, coef=coef)
    results = dict(train_images=len(x), train_sources=sorted({source_id(t.parent) for _,t in train}))
    for side, rel, index in [('left','candidates/raise-left-261125461',0),('right','held-out-raises/raise-right',1)]:
        trial = standing/rel/controller
        assert source_id(trial.parent) not in results['train_sources']
        pixels = {cam: ((x-mean) @ coef + intercept).reshape(y.shape)
                  for cam,x,y in observations(trial/'paired.mp4',trial)}
        cal = json.loads((trial/'blender-views/calibration-and-joints.json').read_text())
        xyz = reconstruct(pixels, cal['views'])
        np.savez_compressed(folder/f'bilateral-{side}-predictions.npz',**pixels,xyz_blender_m=xyz)
        with np.load(trial/'motion.npz') as data:
            p = data['positions_y_up']
            wrist = p[:,20+index][:,[0,2,1]].copy()
            wrist[:,1] *= -1
            height = xyz[:,2+index,2]-xyz[:,index,2]
            truth = p[:,20+index,1]-p[:,16+index,1]
            results[side] = dict(source=source_id(trial.parent),mean_wrist_error_m=float(np.linalg.norm(xyz[:,2+index]-wrist,axis=1).mean()),
                                 peak_m=float(height.max()),true_peak_m=float(truth.max()),timing_error_s=float(data['time_s'][height.argmax()]-data['time_s'][truth.argmax()]))
    (folder/'bilateral-results.json').write_text(json.dumps(results,indent=2)+'\n')
    print(results)


if __name__ == '__main__':
    main()
