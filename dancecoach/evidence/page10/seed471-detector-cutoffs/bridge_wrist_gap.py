"""Propagate a confirmed wrist across available cameras using frozen bilateral matches."""
import json
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
def read(path):
    return json.loads(path.read_text())

predictions = read(here/'low/predictions.json')['rows']
poses = {(r['tick'],r['view']):r['poses'] for r in predictions}
stereo = {r['frame']:r['unique'] for r in read(here/'stereo-bilateral-decisions.json')}
anchor = read(here/'confirmed-wrist-tracks.json')
baseline = anchor['cases']
views = ('front','oblique')


def local_index(raw, previous, max_age, tick):
    if raw is None or previous is None:
        return None
    last, ordered = previous
    if tick-last > max_age:
        return None
    radius = np.linalg.norm(ordered[1]-ordered[0])/2
    valid = [i for i in (0,1) if np.all(np.linalg.norm(raw[[i,1-i]]-ordered,axis=1)<radius)]
    return valid[0] if len(valid)==1 else None


def track(missing):
    previous = dict.fromkeys(views)
    rows = []
    for tick in sorted(stereo):
        pixels = {}
        for v in views:
            options = poses[tick,v]
            valid = len(options)==1 and min(options[0]['scores'][9:11])>=.2
            pixels[v] = np.asarray(options[0]['points'])[9:11] if valid and (v=='front' or tick not in missing) else None
        ids = {v:local_index(pixels[v],previous[v],1 if v=='front' else 5,tick) for v in views}
        if tick==anchor['anchor_frame'] and pixels['oblique'] is not None:
            nearby = np.flatnonzero(np.linalg.norm(pixels['oblique']-anchor['click_px'],axis=1)<=15)
            if len(nearby)==1:
                ids['oblique']=int(nearby[0])
        transfer = None
        pair = stereo[tick] if all(pixels[v] is not None for v in views) else None
        if pair is not None:
            f,o = ids['front'],ids['oblique']
            swap = int(pair['swap_front'])
            if f is None and o is not None:
                ids['front']=o^swap
                transfer='oblique to front'
            elif o is None and f is not None:
                ids['oblique']=f^swap
                transfer='front to oblique'
            elif f is not None and o is not None and f!=o^swap:
                ids=dict.fromkeys(views)
                previous=dict.fromkeys(views)
                transfer='conflict'
        row=dict(frame=tick,transfer=transfer)
        for v in views:
            idx=ids[v]
            row[v]=None
            if idx is not None:
                ordered=pixels[v][[idx,1-idx]]
                previous[v]=(tick,ordered)
                row[v]=ordered[0].tolist()
        rows.append(row)
    return rows


cases={}
for name in baseline:
    missing=set()
    if name!='continuous':
        first,length=map(int,name.split('+'))
        missing=set(range(first,first+length))
    cases[name]=track(missing)
path=here/'bridge-wrist-decisions.json'
path.write_text(json.dumps(cases,separators=(',',':'))+'\n')

rig=here.parents[2]/'motiongpt/standing-set/candidates/raise-right-261125471/standing-controller-50hz-d450-world-arms2x/blender-views/calibration-and-joints.json'
uv={v:np.array(cam['pixels'])[::10,[21,20],:2] for v,cam in read(rig)['views'].items()}
results={}
for name,rows in read(path).items():
    scores={}
    for v in views:
        accepted=[r for r in rows if r[v] is not None]
        wrong=[]
        for r in accepted:
            right,left=np.linalg.norm(uv[v][r['frame']]-r[v],axis=1)
            if left<=right:wrong.append(r['frame'])
        scores[v]=dict(assigned=len(accepted),wrong_frames=wrong)
    if name!='continuous':
        first,length=map(int,name.split('+'))
        end=first+length
        assert all(r['oblique'] is None for r in rows[first:end])
        for label,series,key in [('bridge',rows,'oblique'),('baseline',baseline[name],'oblique_xy')]:
            scores[label]=dict(first=series[end][key] is not None,ever=any(r[key] is not None for r in series[end:]))
    results[name]=scores
(here/'bridge-wrist-scores.json').write_text(json.dumps(results,indent=2)+'\n')
for method in ['baseline','bridge']:
    print(method,[sum(r[method][k] for n,r in results.items() if n!='continuous') for k in ('first','ever')])
print('continuous',results['continuous'])
print('wrong-side cases',{v:sum(bool(r[v]['wrong_frames']) for r in results.values()) for v in views})
