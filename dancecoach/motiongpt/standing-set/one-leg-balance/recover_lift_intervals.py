"""Recover lift intervals using only frozen predictions and declared camera matrices."""
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
from stereo_ankles import triangulate

out=Path('/output')
matrices=np.asarray(json.loads(Path('/cameras.json').read_text()))
prediction=Path('/predictions.json')
rows=json.loads(prediction.read_text())['records']
points={(r['stream'],r['frame']):r['ankles'] for r in rows}
def intervals(samples):
    runs=[]
    for above,group in itertools.groupby(samples,key=lambda r:r['height_m'] is not None and r['height_m']>.03):
        g=list(group)
        if above:
            runs.append([g[0]['frame'],g[-1]['frame']])
    return runs

def main():
    attempts=[]
    for key,streams in [('original','AB'),('retry','CD')]:
        frames=sorted(f for stream,f in points if stream==streams[0])
        assert frames==list(range(1,frames[-1]+1,10))
        samples=[]
        for frame in frames:
            ankles=[triangulate([points[s,frame][j] for s in streams],matrices) for j in (0,1)]
            dz=float(ankles[1][2]-ankles[0][2]) if all(a is not None for a in ankles) else None
            samples.append(dict(frame=frame,height_m=dz))
        runs=intervals(samples)
        start,end=max(runs,key=lambda pair:pair[1]-pair[0],default=(None,None))
        attempts.append(dict(attempt=key,samples=samples,runs=runs,available=sum(r['height_m'] is not None for r in samples),
                             longest_video_interval_s=None if start is None else [(start-1)/50,(end-1)/50],
                             duration_s=None if start is None else (end-start)/50))
    a,b=[r['duration_s'] for r in attempts]
    (out/'answer.json').write_text(json.dumps(dict(predictions_sha256=hashlib.sha256(prediction.read_bytes()).hexdigest(),
        method='Longest uninterrupted sampled span with right minus left ankle height above 3 cm; missing samples break the span. Two calibrated fixed views at 5 Hz; no floor-load, slip or pelvis observations.',
        attempts=attempts,observed_change_s=None if None in (a,b) else round(b-a,3)),indent=2)+'\n')
if __name__=='__main__':
    main()
