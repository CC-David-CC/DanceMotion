"""Test directional pixel tracking against a stationary torso anchor across each missed detection."""
from collections import Counter
from functools import lru_cache
import hashlib,json
import cv2
import numpy as np
from freeze import here,root,read

out=here/'hold1s'
def key(row):
    return row['case'],row['view'],row['tick']
def load(directory):
    batch=read(directory/'predictions.json')
    assert batch['manifest_sha256']==hashlib.sha256((directory/'boxes.json').read_bytes()).hexdigest()
    return {key(r):r['poses'] for r in batch['rows']}
original=load(here)
recovered=load(out)
inputs={key(r):r for r in read(here/'boxes.json')}
@lru_cache(maxsize=110)
def image(case,view,tick):
    scene={'travel':'travel-scenes/travel-two','orbit':'crossing-scenes/orbit-two'}[case]
    file=root/scene/'blender-shared'/view/f'{tick:04}.png'
    assert hashlib.sha256(file.read_bytes()).hexdigest()==inputs[case,view,tick]['sha256']
    return cv2.imread(str(file),cv2.IMREAD_GRAYSCALE)
def extract(poses):
    p,=poses
    ids=[5,6,11,12]
    return np.array(p['points'],np.float32)[ids],np.array(p['scores'])[ids]>=.2

if __name__=='__main__':
    tracks={}
    decisions=[]
    for item in read(out/'boxes.json'):
        case,view,tick=key(item)
        start=item['donor_tick']
        donor=case,view,start
        anchor,usable=extract(original[donor])
        if donor not in tracks:
            tracks[donor]=(start,anchor,usable)
        previous,xy,valid=tracks[donor]
        assert tick==previous+1
        a,b=image(case,view,previous),image(case,view,tick)
        dest,status,_=cv2.calcOpticalFlowPyrLK(a,b,xy,None,winSize=(21,21),maxLevel=3)
        back,reverse,_=cv2.calcOpticalFlowPyrLK(b,a,dest,None,winSize=(21,21),maxLevel=3)
        valid=valid & status.ravel().astype(bool) & reverse.ravel().astype(bool) & (np.linalg.norm(back-xy,axis=1)<=1)
        tracks[donor]=(tick,dest,valid)
        now,visible=extract(recovered[case,view,tick])
        row=dict(case=case,view=view,tick=tick,donor_tick=start)
        for method,predicted,mask in [('fixed',anchor,usable),('flow',dest,valid)]:
            eligible=mask & visible
            distances=np.linalg.norm(predicted-now,axis=1)
            row[method]=dict(usable=int(eligible.sum()),within_3px=int((eligible & (distances<=3)).sum()))
            row[method]['supported']=row[method]['within_3px']>=3
        decisions.append(row)
    (out/'flow-decisions.json').write_text(json.dumps(decisions,indent=2)+'\n')
    truth={key(r):r['outcome'] for r in read(out/'identity-scores.json')}
    summary={}
    for method in ('fixed','flow'):
        summary[method]={}
        for supported in (True,False):
            summary[method][str(supported)]=dict(Counter(truth[key(r)] for r in decisions if r[method]['supported']==supported))
    print(summary)
    (out/'flow-evaluation.json').write_text(json.dumps(summary,indent=2)+'\n')
