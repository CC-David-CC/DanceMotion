"""Compare preceding-frame and timestamp-interpolated reference pixels for stereo fusion."""
import json
from pathlib import Path

import numpy as np


def load(path):
    return json.loads(path.read_text())


def by_time(samples):
    return {round(s['video_s']*1000):s for s in samples}


def pixel_positions(sample):
    return np.array([joint['pixel_xy'] for joint in sample['landmarks']])


def equations(pixels, clip, resolution):
    x = pixels[:,0] * 2 / resolution[0] - 1
    y = 1 - pixels[:,1] * 2 / resolution[1]
    return [x[:,None]*clip[3]-clip[0], y[:,None]*clip[3]-clip[1]]


def stats(errors):
    values = np.concatenate(errors)*1000
    return dict(count=len(values),mean_mm=float(values.mean()),p95_mm=float(np.percentile(values,95)),
                maximum_mm=float(values.max()))


def main():
    folder = Path(__file__).resolve().parent/'mixed-rate-room'
    manifest = load(folder/'streams.json')
    fixed = load(folder/'wall-rear/capture.json')
    moving = load(folder/'mobile/capture.json')
    left = by_time(load(folder/'wall-rear/landmarks.json')['samples'])
    right = by_time(load(folder/'mobile/landmarks.json')['samples'])
    fixed_views = by_time(fixed['samples'])
    moving_views = by_time(moving['samples'])
    errors = {mode:{'all':[], 'directly_visible':[]} for mode in ('preceding','interpolated')}
    for t,before,after in manifest['brackets']:
        assert before < t < after
        assert fixed_views[before]['world_to_camera'] == fixed_views[after]['world_to_camera']
        fixed_clip = np.array(fixed['projection']) @ fixed_views[before]['world_to_camera']
        moving_clip = np.array(moving['projection']) @ moving_views[t]['world_to_camera']
        first = pixel_positions(left[before])
        fraction = (t-before)/(after-before)
        halfway = first + fraction*(pixel_positions(left[after])-first)
        mobile_rows = equations(pixel_positions(right[t]),moving_clip,moving['design']['resolution_px'])
        truth = np.array([j['world_m'] for j in right[t]['landmarks']])
        visible = np.logical_and.reduce([[j['center_ray']=='target_marker' for j in s['landmarks']]
                                         for s in (left[before],left[after],right[t])])
        for mode, pixels in [('preceding',first),('interpolated',halfway)]:
            rows = equations(pixels,fixed_clip,fixed['design']['resolution_px']) + mobile_rows
            _,_,vh = np.linalg.svd(np.stack(rows,axis=1))
            h = vh[:,-1]
            distance = np.linalg.norm(h[:,:3]/h[:,3:4]-truth,axis=1)
            assert np.isfinite(distance).all()
            errors[mode]['all'].append(distance)
            errors[mode]['directly_visible'].append(distance[visible])
    report = {mode:{name:stats(series) for name,series in groups.items()} for mode,groups in errors.items()}
    report['inputs'] = 'Reference projected pixels and supplied calibration; 3D truth evaluated at mobile subframe times.'
    (folder/'alignment-check.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__=='__main__':
    main()
