"""Score published stereo reach on frozen RGB arm predictions from two sized rigs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from selenium import webdriver
from selenium.webdriver.chrome.service import Service

here = Path(__file__).resolve().parent
root = here.parents[1]
views = ('front', 'oblique')
joints = [17, 19, 21]


def calibration(cameras):
    intrinsics, poses, sizes = [], [], []
    for name in views:
        camera = cameras[name]
        width, height = camera['resolution']
        sizes.append([width, height])
        p = np.asarray(camera['projection'])
        intrinsics.append([[p[0, 0]*width/2, 0, (1-p[0, 2])*width/2],
                           [0, p[1, 1]*height/2, (1+p[1, 2])*height/2], [0, 0, 1]])
        poses.append(np.diag([1, -1, -1, 1]) @ camera['world_to_camera'])
    relative = poses[1] @ np.linalg.inv(poses[0])
    return dict(k=intrinsics, d=[[0]*5]*2, sizes=sizes, r=relative[:3, :3].tolist(),
                t=(relative[:3, 3]*1000).tolist())


def measure(browser, cal, pixels):
    pairs = np.stack([p / size for p, size in zip(pixels, cal['sizes'])], axis=2)
    values = browser.execute_async_script("""
        const [cal, frames, done] = arguments;
        import('./stereo-arm.js').then(({stereoArmReach})=>{
          const keys=['right_shoulder','right_elbow','right_wrist'];
          done(frames.map(points=>stereoArmReach(cal,'right',name=>points[keys.indexOf(name)])));
        }).catch(e=>done({error:String(e)}));
    """, cal, pairs.tolist())
    return np.asarray(values, dtype=float)*100


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--local-patches', action='store_true')
parser.add_argument('--paired-patches', action='store_true')
parser.add_argument('--length-checked', action='store_true')
parser.add_argument('--wave',action='store_true')
parser.add_argument('--sized-wave',action='store_true')
parser.add_argument('--recovered',action='store_true')
parser.add_argument('--agreement',action='store_true')
parser.add_argument('--flow',action='store_true')
parser.add_argument('--full-rate-flow',action='store_true')
args = parser.parse_args()
patches = args.local_patches
archive = 'arm-patch-predictions.npz' if patches else 'arm-size-predictions.npz'
output = 'rgb-reach-patches.json' if patches else 'rgb-reach-size.json'
if args.paired_patches:
    archive, output = 'arm-paired-patch-predictions.npz', 'rgb-reach-paired-patches.json'
if args.length_checked:
    archive, output = 'arm-length-checked-predictions.npz', 'rgb-reach-length-checked.json'
if args.recovered:
    archive, output = 'arm-recovered-predictions.npz', 'rgb-reach-recovered.json'
if args.agreement:
    archive, output = 'arm-agreement-predictions.npz', 'rgb-reach-agreement.json'
if args.flow:
    archive, output = 'arm-flow-predictions.npz', 'rgb-reach-flow.json'
if args.full_rate_flow:
    archive, output = 'arm-flow-50hz-predictions.npz', 'rgb-reach-flow-50hz.json'
options = webdriver.ChromeOptions()
options.add_argument('--headless=new')
options.add_argument('--no-sandbox')
report = dict(units='percentage points of 3D shoulder-to-wrist reach relative to same-arm length',
              scope='One right-raise performance, two body builds, known fixed cameras and synchronized 5 Hz RGB predictions on synthetic backgrounds.',
              trials={})
paths=sorted((root/'motiongpt/standing-set/raise-right').glob('*-body*-scaled-gains/blender-views/size-test/'+archive))
if args.wave:
    paths=[root/'motiongpt/standing-set/candidates/right-wave-261125451/standing-controller-50hz-d450/blender-views/size-test'/archive]
    report['scope']='Separate synthetic right-wave source, one rig and two fixed cameras, sampled at 5 Hz.'
    output=output.replace('.json','-wave.json')
if args.sized_wave:
    source=root/'motiongpt/standing-set/candidates/right-wave-261125451'
    paths=sorted(source.glob('*-body*-scaled-gains/blender-views/size-test/'+archive))
    report['scope']='One separate right-wave source on two resized rigs, fixed calibrated cameras and synchronized 5 Hz PNGs.'
    output=output.replace('.json','-sized-wave.json')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'), options=options) as browser:
    browser.get('https://arpa.net.ai/dancecoach/9/live/')
    for path in paths:
        trial = path.parents[2]
        cameras = json.loads((path.parents[1]/'calibration-and-joints.json').read_text())['views']
        cal = calibration(cameras)
        with np.load(path) as data:
            frames = data['frame_indices']
            predicted = measure(browser, cal, [data[v+'_pixels'] for v in views])
        with np.load(trial/'motion.npz') as data:
            arm = data['positions_y_up'][frames][:, joints]
        truth = 100*np.linalg.norm(arm[:, 2]-arm[:, 0], axis=1)/np.linalg.norm(np.diff(arm,axis=1),axis=2).sum(axis=1)
        exact = measure(browser, cal, [np.asarray(cameras[v]['pixels'])[frames][:, joints] for v in views])
        np.testing.assert_allclose(exact, truth, atol=0.001)
        valid = np.isfinite(predicted)
        errors = np.abs(predicted[valid]-truth[valid])
        report['trials'][trial.name] = dict(prediction_archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            frames=len(frames), measured=int(valid.sum()), mean_abs_error_pp=float(errors.mean()) if len(errors) else None,
            max_abs_error_pp=float(errors.max()) if len(errors) else None,
            always_straight_mean_abs_error_on_measured_pp=float(np.mean(100-truth[valid])) if valid.any() else None,
            samples=[dict(frame_index=int(i), truth_percent=float(y), estimate_percent=float(p) if np.isfinite(p) else None)
                     for i,y,p in zip(frames,truth,predicted)])
assert len(report['trials']) == (1 if args.wave else 2)
(here/'stereo-wrist'/output).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
for name,trial in report['trials'].items():
    print(name, {k:v for k,v in trial.items() if k not in ('samples','prediction_archive_sha256')})
