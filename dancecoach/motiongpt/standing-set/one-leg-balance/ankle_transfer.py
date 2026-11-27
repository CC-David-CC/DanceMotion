"""Evaluate ankle-height false positives on two separate frozen-bank performances."""
import json
import subprocess
import sys
import numpy as np
from score import here,digest
from stereo_ankles import triangulate

out=here/'ankle-transfer'
out.mkdir(exist_ok=True)
calpath=here/'balance-left-1-views/blender-views/calibration-and-joints.json'
cal=json.loads(calpath.read_text())['views']
matrices=[np.array(cal[k]['projection'])@cal[k]['world_to_camera'] for k in ('front','oblique')]
trials=[]
for side,source,scale in [('left','raise-left-261125911',0.9),('right','right-wave-261125914',1.1)]:
    trial,=(here.parent/'frozen-bank-02'/source).glob(f'*body{scale}-*')
    dest=out/side
    dest.mkdir(exist_ok=True)
    subprocess.run([sys.executable,str(here.parents[1]/'render_bend_skin.py'),'--trial',str(trial),
                    '--calibration',str(calpath),'--plain','--black-background','--body-scale',str(scale),
                    '--frames-dir',str(dest),'--output',str(dest/'paired.mp4')],check=True)
    trials.append(trial)
summary=[]
for mode in ('trained','tracked'):
    subprocess.run(['bash',str(here/'observe_recovery.sh'),'--'+mode,'transfer'],check=True)
    predictions=out/f'{mode}-recovery-ankle-predictions.json'
    rows=json.loads(predictions.read_text())['records']
    points={(r['stream'],r['frame']):r['ankles'] for r in rows}
    for streams,trial in zip(('AB','CD'),trials):
        with np.load(trial/'motion.npz') as m:
            truth=m['positions_y_up'][::10,8,1]-m['positions_y_up'][::10,7,1]
        estimates=[]
        for i in range(len(truth)):
            ankles=[triangulate([points[s,1+10*i][j] for s in streams],matrices) for j in range(2)]
            estimates.append(float(ankles[1][2]-ankles[0][2]) if all(a is not None for a in ankles) else np.nan)
        est=np.array(estimates)
        valid=np.isfinite(est)
        neutral=np.abs(truth)<=.03
        summary.append(dict(trial=str(trial.relative_to(here.parent)),mode=mode,source_sha256=digest(trial.parent/'motion.npz'),
                            predictions_sha256=digest(predictions),realized_sha256=digest(trial/'motion.npz'),
                            samples=len(truth),available=int(valid.sum()),reference_neutral=int(neutral.sum()),
                            false_lifts=int((neutral & (np.abs(est)>.03)).sum()),
                            mae_cm=float(100*np.mean(np.abs(truth[valid]-est[valid]))) if valid.any() else None))
(out/'scores.json').write_text(json.dumps(summary,indent=2)+'\n')
