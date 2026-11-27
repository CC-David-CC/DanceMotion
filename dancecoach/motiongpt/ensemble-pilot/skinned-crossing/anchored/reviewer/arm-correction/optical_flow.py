"""Causal RGB alternative for a noisy wrist. Freeze both clips before evaluation."""
from collections import Counter
import json
import sys
from pathlib import Path
import cv2
import numpy as np
import experiment as ex

here=Path(__file__).resolve().parent
folder=ex.repo/'anchored/placement'


def track(prev,im,points):
    xy=np.float32(points).reshape(-1,1,2)
    forward,ok,_=cv2.calcOpticalFlowPyrLK(prev,im,xy,None)
    back,back_ok,_=cv2.calcOpticalFlowPyrLK(im,prev,forward,None)
    good=(ok[:,0]>0)&(back_ok[:,0]>0)&(np.linalg.norm((back-xy)[:,0],axis=1)<=1.5)
    return forward[:,0],good


def freeze(case):
    output=[]
    rows=ex.predictions(folder)
    for v in ('front','orbit'):
        previous=None
        state=[]
        for row in sorted((r for r in rows if r['case']==case and r['view']==v),key=lambda r:r['tick']):
            t=row['tick']
            im=cv2.imread(str(folder/case/v/f'{t:04d}.png'),cv2.IMREAD_GRAYSCALE)
            centers=[np.mean(np.array(p['points'])[[11,12]],axis=0) for p in row['poses']]
            new=[]
            for i,pose in enumerate(row['poses']):
                arm=np.array(pose['points'])[ex.coco]
                near=[(c,points,age) for c,points,age in state if np.linalg.norm(c-centers[i])<=15]
                ages=np.zeros(6,dtype=int)
                if len(near)==1 and sum(np.linalg.norm(c-near[0][0])<=15 for c in centers)==1:
                    _,points,age=near[0]
                    flow,good=track(previous,im,points)
                    # Give short, reversible priority to a feature that still tracks in both directions.
                    use=good & (np.linalg.norm(flow-arm,axis=1)>5) & (age<8)
                    arm[use]=flow[use]
                    ages[use]=age[use]+1
                new.append((centers[i],arm,ages))
            output.append(dict(view=v,tick=t,corrected=[p.tolist() for _,p,_ in new]))
            previous,state=im,new
    (here/(case+'-flow.json')).write_text(json.dumps(output))


if __name__=='__main__':
    cv2.setNumThreads(2)
    for case in ('stand','wave'):
        freeze(case)
    results={}
    for case in ('stand','wave'):
        rows=ex.score(case,prediction_suffix='-flow.json')
        results[case]=rows
        print(case,Counter((r['truth'],r['reading']['corrected']) for r in rows))
    (here/'flow-evaluation.json').write_text(json.dumps(results))
