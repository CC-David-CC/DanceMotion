"""Render both matched overhead reach experiments at their recorded 50 Hz."""
import json
from pathlib import Path
import subprocess

import numpy as np
from draw_comparison import write_frames

out=Path(__file__).resolve().parent
site=out.parents[2]/'site/6'
results=json.loads((out/'results.json').read_text())
corrected=json.loads((out/'retarget-results.json').read_text())
filename='overhead-retarget.mp4'
runs=[]
for trial in corrected:
    base=next(r for r in results['results'] if r['gain']==1 and r['scale']==trial['scale'])
    for folder in [out.parent/base['run'],out/trial['run']]:
        with np.load(folder/'motion.npz') as a:
            runs.append(a['positions_y_up'])
assert len({len(r) for r in runs})==1
cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x340','-r','50','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(site/filename)]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as ff:
    write_frames(ff,runs,'left')
    ff.stdin.close()
    if ff.wait(): raise RuntimeError('encoder failed')
event=dict(id='head-relative-overhead',label='Overhead reach on two body sizes',session='Head-relative overhead retargeting',subject='Two simulated builds, one left raise',
           video=filename,start_s=0,end_s=len(runs[0])/50,units='peak wrist clearance above head joint in same-side arm lengths',
           original=[r['actual_max_clearance'] for r in results['results'] if r['gain']==1],build_order=['smaller','larger'],
           corrected=[dict(peak=r['peak_clearance'],above_head_samples=r['above_head_samples'],sole_support_samples=r['supported_samples'],frames=r['frames'],in_place=r['movement']['in_place']) for r in corrected])
p=site/'events.json'
catalog=json.loads(p.read_text())
catalog['events']=[e for e in catalog['events'] if e['id']!=event['id']]+[event]
p.write_text(json.dumps(catalog,indent=2)+'\n')
