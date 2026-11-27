"""Test frozen paired-arm weights on the separate 50 Hz actuated right-hand wave."""
import hashlib
import json
import numpy as np
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from paired_arm import bank, here, paired_sample, predict, read

from wave_views import cal, extrinsics, folder, matrices, measure, poses, views

weights_file = here/'paired-arm.npz'
weights = np.load(weights_file)['weights']

rows = []
options = webdriver.ChromeOptions()
options.add_argument('--headless=new')
options.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as browser:
    browser.get('https://arpa.net.ai/dancecoach/9/live/')
    for lag in range(5):
        pixels, estimates = [], []
        for tick in range(4,len(poses)//2):
            people = [poses['front',tick],poses['oblique',tick-lag]]
            def arm_pixels(detections):
                if len(detections)!=1:
                    return [None]*3
                p = detections[0]
                return [(np.asarray(p['points'][i])/320).tolist() if p['scores'][i]>=.2 else None for i in (6,8,10)]
            pixels.append([arm_pixels(p) for p in people])
            sample = paired_sample(people,matrices,1)
            estimate = None
            if sample is not None:
                fit = predict(sample,weights,1)
                estimate = measure(fit + (sample[1][-1]-fit[-1]))
            estimates.append(estimate)
        raw = browser.execute_async_script("""
            const [cal,pairs,done]=arguments;
            import('./stereo-arm.js').then(({reconstructPoint,stereoArmReach})=>done(pairs.map(pair=>{
              const lookup=n=>pair.map(v=>v[['right_shoulder','right_elbow','right_wrist'].indexOf(n)]);
              const wrist=reconstructPoint(cal,lookup('right_wrist')), reach=stereoArmReach(cal,'right',lookup);
              return reach===null?null:[wrist.xyz[2]/10,100*reach];
            }))).catch(e=>done(String(e)));
        """,cal,pixels)
        assert isinstance(raw,list) and len(raw)==len(estimates)
        rows.extend(dict(tick=t,lag=lag,browser=b,anchored=a) for t,(b,a) in enumerate(zip(raw,estimates),4))
frozen = here/'wave-arm-frozen.json'
frozen.write_text(json.dumps(dict(weights_sha256=hashlib.sha256(weights_file.read_bytes()).hexdigest(),rows=rows))+'\n')

trial = bank.parents[1]/read(folder/'stereo-verification.json')['trial']
with np.load(trial/'motion.npz') as motion:
    world = motion['positions_y_up'][:,[17,19,21]][:,:,[0,2,1]].copy()
world[:,:,1] *= -1
labels = read(trial/'blender-views/calibration-and-joints.json')['views']
for view,mat in zip(views,matrices):
    projected = world@mat[:,:3].T + mat[:,3]
    assert np.max(abs(projected[:,:,:2]/projected[:,:,2:] - np.asarray(labels[view]['pixels'])[:,[17,19,21]]))<.001
scores = {}
for lag in range(5):
    samples = [r for r in rows if r['lag']==lag]
    paired = [r for r in samples if r['browser'] is not None and r['anchored'] is not None]
    scores[lag] = dict(total=len(samples),browser_available=sum(r['browser'] is not None for r in samples),matched=len(paired))
    extras = [r for r in samples if r['browser'] is None and r['anchored'] is not None]
    scores[lag]['additional_if_gate_bypassed'] = dict(count=len(extras), both_within_ten=sum(
        bool((abs(np.asarray(r['anchored'])-measure(world[r['tick']]))<=10).all()) for r in extras))
    for method in ('browser','anchored'):
        errors = np.array([abs(np.asarray(r[method])-measure(world[r['tick']])) for r in paired]).reshape(-1,2)
        scores[lag][method] = dict(both_within_ten=int((errors<=10).all(axis=1).sum()),
                                   median_cm_and_points=np.median(errors,axis=0).tolist() if len(errors) else None)
(here/'wave-arm-scores.json').write_text(json.dumps(scores,indent=2)+'\n')
print(scores)
