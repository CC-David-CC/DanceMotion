"""Exercise the deployed stereo reach metric on realized 50 Hz rig trajectories."""
import json
from pathlib import Path

import numpy as np
from selenium import webdriver
from selenium.webdriver.chrome.service import Service

here = Path(__file__).resolve().parent
trials = here.parents[1] / 'motiongpt/standing-set/raise-right'
options = webdriver.ChromeOptions()
options.add_argument('--headless=new')
options.add_argument('--no-sandbox')
rows = []
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'), options=options) as browser:
    browser.get('https://arpa.net.ai/dancecoach/9/live/')
    for path in sorted(trials.glob('*-body*-scaled-gains/motion.npz')):
        with np.load(path) as data:
            arm = data['positions_y_up'][:, [17, 19, 21]].astype(float) * 1000
        truth = np.linalg.norm(arm[:, 2]-arm[:, 0], axis=1) / np.linalg.norm(np.diff(arm, axis=1), axis=2).sum(axis=1)
        arm[:, :, 1] *= -1
        arm += [0, 900, 3500]
        def project(offset):
            return ((arm[:, :, :2] - [offset, 0]) / arm[:, :, 2:] * 500 + [320, 240]) / [640, 480]
        pairs = np.stack([project(0), project(350)], axis=2)
        results = browser.execute_async_script("""
          const [frames,done]=arguments;
          import('./stereo-arm.js').then(({stereoArmReach})=>{
            const k=[[500,0,320],[0,500,240],[0,0,1]],d=[0,0,0,0,0];
            const cal={k:[k,k],d:[d,d],r:[[1,0,0],[0,1,0],[0,0,1]],t:[-350,0,0],sizes:[[640,480],[640,480]]};
            const measure=frame=>stereoArmReach(cal,'right',key=>frame[['right_shoulder','right_elbow','right_wrist'].indexOf(key)]);
            done({values:frames.map(measure),missing:measure([frames[0][0],[null,null],frames[0][2]])});
          }).catch(e=>done({error:String(e)}));
        """, pairs.tolist())
        assert results['missing'] is None
        error = np.abs(np.array(results['values'])-truth)
        assert error.max() < 1e-7
        rows.append(dict(rig=path.parent.name, frames=len(arm), max_absolute_ratio_error=float(error.max())))
assert len(rows) >= 2
(here/'stereo-wrist/reach-size-check.json').write_text(json.dumps(dict(
    inputs='Exact synchronized landmark projections from two ideal calibrated cameras, right raise', trials=rows), indent=2)+'\n')
