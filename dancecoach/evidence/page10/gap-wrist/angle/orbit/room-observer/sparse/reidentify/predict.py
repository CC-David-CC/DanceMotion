"""Recover a wrist directly from the first tap, without intermediate image observations."""
from pathlib import Path
import hashlib
import json
import cv2
import numpy as np

import argparse
parser=argparse.ArgumentParser()
parser.add_argument("--direct",action="store_true")
parser.add_argument("--cotracker",action="store_true")
parser.add_argument("--cotracker25",action="store_true")
parser.add_argument("--merged",action="store_true")
args=parser.parse_args()
direct=args.direct
method="cotracker-merged" if args.merged else "cotracker25" if args.cotracker25 else "cotracker" if args.cotracker else "direct" if direct else "predictions"
dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
dis.setFinestScale(0)
here=Path(__file__).resolve().parent
site=here.parents[7]/'site/10/wrist-track'
protocol=json.loads((here/'protocol.json').read_text())
for take in protocol['clips']:
    source=site/take
    rig=json.loads((source/'rig.json').read_text())
    first=json.loads((here.parent/f'{take}-at_loss.json').read_text())['observations'][0]
    assert first['tick']==0 and first['method']=='reviewer selection'
    templates=[]
    for view,xy in zip(('front','oblique'),first['points']):
        x,y=np.rint(xy).astype(int)
        image=cv2.imread(str(source/view/'0.jpg'),0)
        templates.append((view,image[y-7:y+8,x-7:x+8],np.array(xy)-[x,y],image,np.array(xy)))
    track_folder=here/'merged' if args.merged else here/'25hz' if args.cotracker25 else here
    tracks=json.loads((track_folder/f'{take}-tracks.json').read_text()) if method.startswith('cotracker') else None
    predictions=[]
    k1,k2=np.array(rig['k'])
    p1=k1@np.eye(3,4)
    for row in rig['rows'][1:]:
        tick=row['tick']
        peaks=[]
        for view,patch,offset,initial,anchor in templates:
            image=cv2.imread(str(source/view/f'{tick}.jpg'),0)
            if tracks:
                v=tracks['views'][view]
                i=v['ticks'].index(tick)
                assert hashlib.sha256((source/view/f'{tick}.jpg').read_bytes()).hexdigest()==v['image_sha256'][i]
                xy=np.array(v['pixels'][i])
                valid=v['visible'][i] and np.all(xy>=0) and np.all(xy<320)
                peaks.append([(xy,1.)] if valid else [])
                continue
            if direct:
                forward=dis.calc(initial,image,None)
                reverse=dis.calc(image,initial,None)
                def sample(flow,point):
                    return cv2.getRectSubPix(flow[:,:,0],(1,1),tuple(point))[0,0],cv2.getRectSubPix(flow[:,:,1],(1,1),tuple(point))[0,0]
                xy=anchor+sample(forward,anchor)
                good=np.all(xy>=0) and np.all(xy<319) and np.linalg.norm(xy+sample(reverse,xy)-anchor)<=2
                peaks.append([(xy,1.)] if good else [])
                continue
            corr=cv2.matchTemplate(image,patch,cv2.TM_CCOEFF_NORMED)
            candidates=[]
            for _ in range(8):
                _,quality,_,(x,y)=cv2.minMaxLoc(corr)
                if quality<.65:break
                candidates.append((np.array([x+7,y+7])+offset,quality))
                corr[max(0,y-8):y+9,max(0,x-8):x+9]=-1
            peaks.append(candidates)
        r,t=np.array(row['r']),np.array(row['t'])
        p2=k2@np.column_stack((r,t))
        pairs=[]
        for a,qa in peaks[0]:
            for b,qb in peaks[1]:
                h=cv2.triangulatePoints(p1,p2,a,b).ravel()
                if abs(h[-1])<1e-10:continue
                xyz=h[:3]/h[-1]
                other=r@xyz+t
                if min(xyz[2],other[2])<=0:continue
                ray=r.T@other
                angle=np.degrees(np.arctan2(np.linalg.norm(np.cross(xyz,ray)),xyz@ray))
                if angle<1:continue
                u,v=k1@xyz,k2@other
                error=max(np.linalg.norm(u[:2]/u[2]-a),np.linalg.norm(v[:2]/v[2]-b))
                if error<=2:pairs.append(dict(score=(qa+qb)/2,xyz_mm=xyz.tolist(),points=[a.tolist(),b.tolist()],error_px=error))
        pairs.sort(key=lambda p:-p['score'])
        accepted=bool(pairs and (len(pairs)==1 or pairs[0]['score']-pairs[1]['score']>=.06))
        predictions.append(dict(tick=tick,accepted=accepted,candidates=pairs))
    output=here/f'{take}-{method}.json' 
    output.write_text(json.dumps(dict(anchor=first['points'],rows=predictions),indent=1)+'\n')
    print(take,hashlib.sha256(output.read_bytes()).hexdigest(),sum(p['accepted'] for p in predictions))
