"""Publish all seven archived transfer comparisons in one time-indexed replay."""
import json
from pathlib import Path
import subprocess
import numpy as np
from draw_comparison import write_frames

out=Path(__file__).resolve().parent
site=out.parents[2]/'site/6'
rows=json.loads((out/'transfer-results.json').read_text())
groups={}
for row in rows:
    groups.setdefault(row['digest'],[]).append(row)
filename='overhead-transfer-suite.mp4'
cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x340','-r','50','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(site/filename)]
frame=0
events=[]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as ff:
    for digest,pair in groups.items():
        runs=[]
        for row in sorted(pair,key=lambda r:r['scale']):
            for trial in row['trials']:
                with np.load(out/trial['run']/'motion.npz') as a:
                    runs.append(a['positions_y_up'])
        assert len(runs)==4 and len({len(r) for r in runs})==1
        side=row['observed_side']
        write_frames(ff,runs,side)
        events.append(dict(id='overhead-archive-'+digest[:8],session='Seven archive raise transfers',subject='Two simulated builds',video=filename,label=Path(row['source']).parent.name+' / observed '+side,
            start_s=frame/50,end_s=(frame+len(runs[0]))/50,source_peak_in_arm_lengths=round(row['source_peak'],3),
            builds=[dict(scale=r['scale'],original_pass=r['trials'][0]['passed'],adjusted_pass=r['trials'][1]['passed'],
                    adjusted_peak_in_arm_lengths=round(r['trials'][1]['peak'],3),sole_support_every_sample=r['trials'][1]['supported_samples']==r['trials'][1]['frames']) for r in pair]))
        frame+=len(runs[0])
    ff.stdin.close()
    if ff.wait(): raise RuntimeError('encoder failed')
p=site/'events.json'
catalog=json.loads(p.read_text())
catalog['events']=[e for e in catalog['events'] if e.get('video')!=filename]+events
p.write_text(json.dumps(catalog,indent=2)+'\n')
(site/'overhead-transfer-results.json').write_text(json.dumps(rows,indent=2)+'\n')
