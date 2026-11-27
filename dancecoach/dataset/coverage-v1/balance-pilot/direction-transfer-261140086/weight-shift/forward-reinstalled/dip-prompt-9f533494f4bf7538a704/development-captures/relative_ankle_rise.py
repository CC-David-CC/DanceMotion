"""Compare standing-referenced left ankle rise with the rise relative to the supporting ankle."""
import json
from pathlib import Path
import numpy as np
from stereo_lag import camera_rays

root = Path(__file__).resolve().parent
rows = []
for rig in ('small','baseline','large'):
    files = [root/'mediapipe-ankles.json',root/'side-ankles.json'] if rig=='small' else [root/(rig+'-rgb')/'predictions.json']
    observations = {(r['frame'],r['stream']):r['ankles'] for path in files for r in json.loads(path.read_text())['records']}
    with np.load(root/'261140086-0'/('mri-'+rig)/'training.npz') as pack:
        room = pack['rooms'].tolist().index('studio')
        cameras = [pack['cameras'].tolist().index(name) for name in ('Fixed','LowDolly','Side')]
        joints = [pack['joint_names'].tolist().index(s+'_ankle') for s in ('left','right')]
        series = []
        for tick in range(0,501,10):
            pairs = [observations[tick,s] for s in 'ABC']
            usable = [i for i,pair in enumerate(pairs) if None not in pair]
            if len(usable)<2:
                continue
            ids = [cameras[i] for i in usable]
            heights = []
            for j in range(2):
                origins,rays = camera_rays(np.array([pairs[i][j] for i in usable]),pack['cv'][room,tick,ids],pack['K'][room,tick,ids])
                proj = np.eye(3)-rays[:,:,None]*rays[:,None,:]
                pos = np.linalg.solve(proj.sum(0),(proj@origins[:,:,None]).sum(0)[:,0])
                heights.append(pos[2])
            series.append([tick,*heights,*pack['xyz'][tick,joints,2]])
    s = np.array(series)
    for relative in (False,True):
        values = s[:,[1,3]].copy()
        if relative:
            values -= s[:,[2,4]]
        rise = 1000*(values-np.median(values[s[:,0]<=10],axis=0))
        hold = rise[(s[:,0]>=160)&(s[:,0]<=325)]
        rows.append(dict(rig=rig,support_relative=relative,standing_samples=int((s[:,0]<=10).sum()),hold_samples=len(hold),
                         estimate_mm=float(np.median(hold[:,0])),reference_mm=float(np.median(hold[:,1])),
                         median_absolute_error_mm=float(np.median(abs(hold[:,0]-hold[:,1])))))
(root/'relative-ankle-rise.json').write_text(json.dumps(rows,indent=2)+'\n')
