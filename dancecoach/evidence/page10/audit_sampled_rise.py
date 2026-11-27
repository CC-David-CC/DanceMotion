"""Measure sampled peak coverage and pose error in each saved virtual camera's own projection."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from replay_pose_service import infer


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rise(arm):
    lengths = np.linalg.norm(np.diff(arm, axis=-2), axis=-1)
    return (arm[..., 0, 1]-arm[..., 2, 1])/lengths.sum(axis=-1)


def observed(pose):
    if pose['detected_up_to_two'] != 1:
        return None
    names = ['right_shoulder','right_elbow','right_wrist']
    if any(n not in pose['points'] for n in names):
        return None
    arm = np.array([pose['points'][n][:2] for n in names])*pose['size']
    if min(np.linalg.norm(np.diff(arm, axis=0), axis=1)) < 2:
        return None
    return float(rise(arm))


def main(archive, run_report):
    root = Path(__file__).resolve().parents[2]
    report = read(run_report)
    source = root/'site/10/raise-right-two-views.mp4'
    calibration = root/report['calibration_file']
    assert digest(source)==report['source_sha256']
    assert digest(calibration.parents[1]/'motion.npz')==report['motion_sha256']
    review_path = archive/'dancecoach-answer-review.json'
    review = read(review_path)
    timing = read(archive/'dancecoach-room-timing.json')
    assert timing['room_id']==review['timing']['room_id'] and review['criterion']['side']=='right'
    media = review['replay_media']
    encoded = {k:base64.b64decode(v.split(',')[1]) for k,v in media['images'].items()}
    poses = dict(zip(encoded,infer(encoded.values()),strict=True))
    for pose in poses.values():
        assert any(all(pose['producer'][k]==p[k] for k in ('code_sha256','model_sha256'))
                   for p in timing['pose_producers'])
    (archive/'rise-pose-responses.json').write_text(json.dumps(poses)+'\n')
    rgb = subprocess.check_output(['ffmpeg','-v','error','-i',str(source),'-f','rawvideo','-pix_fmt','bgr24','-'])
    panels = np.frombuffer(rgb,np.uint8).reshape(-1,2,320,320,3).astype(np.int16)
    views = read(calibration)['views']
    results = {}
    for interval, sequence in media['intervals'].items():
        results[interval] = {}
        for camera,name in enumerate(('front','oblique')):
            truth = rise(np.array(views[name]['pixels'])[::10,[17,19,21],:2])
            assert len(truth)==len(panels)
            rows = []
            for frame in sequence['frames']:
                item = frame if camera==0 else frame.get('companion')
                if item is None:
                    continue
                key = item['image']
                image = cv2.imdecode(np.frombuffer(encoded[key],np.uint8),cv2.IMREAD_COLOR)
                costs = np.abs(panels[:,camera]-image).mean(axis=(1,2,3))
                candidates = np.flatnonzero(costs<=costs.min()+.25)
                row = dict(frame=item['frame'], source_candidates=candidates.tolist(),
                           source_min=float(truth[candidates].min()),source_max=float(truth[candidates].max()),
                           jpeg_mae=float(costs.min()), estimate=observed(poses[key]))
                if camera==0:
                    assert (row['estimate'] is not None)==frame['wrist_measured']
                rows.append(row)
            measured = [r for r in rows if r['estimate'] is not None]
            def peak_bounds(group):
                return [max(r[k] for r in group) for k in ('source_min','source_max')] if group else None
            results[interval][name] = dict(samples=len(rows),measured=len(measured),
                estimated_peak=max((r['estimate'] for r in measured),default=None),
                source_peak_on_measured=peak_bounds(measured),source_peak_on_all=peak_bounds(rows),rows=rows)
    output = dict(review_sha256=digest(review_path), video_sha256=digest(source), calibration_sha256=digest(calibration),
                  units='Projected arm lengths above the shoulder in each camera. Source bounds include panels within 0.25 mean absolute pixel levels of the nearest decoded source panel.',
                  intervals=results)
    (archive/'sampled-rise.json').write_text(json.dumps(output,indent=2)+'\n')
    for interval,views in results.items():
        for name,result in views.items():
            print(interval,name,{k:v for k,v in result.items() if k!='rows'})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('run_report',type=Path)
    args=parser.parse_args()
    main(args.archive,args.run_report)
