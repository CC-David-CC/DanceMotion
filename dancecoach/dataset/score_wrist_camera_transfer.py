"""Transfer the frozen wave wrist refiner to browser-encoded Blender camera captures."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from refine_wrist_patches import patch, distances, weights, root, folder, observations

sys.path.insert(0,str(root/'motiongpt/ensemble-pilot'))
from triangulation import triangulate

bank=root/'motiongpt/standing-set/clearance-bank'
archive=root/'evidence/page10/phone-camera-rotation'
resize=np.array([[.75,0,-.125],[0,.75,-.125],[0,0,1]])
layouts=['reserved-raises/original-rig','reserved-raises','body-transfer','open-arms-transfer','open-arms-5hz']


def read(path):
    return json.loads(path.read_text())


parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--mixed',action='store_true')
parser.add_argument('--both-wrists',action='store_true')
args=parser.parse_args()
if args.both_wrists and not args.mixed:
    parser.error('--both-wrists requires --mixed')
if args.mixed:
    folder=folder/('mixed-mirrored' if args.both_wrists else 'mixed')
    weights=folder/'model.npz'

rows=[]
with np.load(weights) as model:
    # Fix the appearance threshold on an independent same-rig clip without its labels.
    calibration_patches=np.stack([patch(im,point) for _,_,im,point in observations(453)])
    closest=distances(calibration_patches,model['support']).min(axis=1)
    threshold=float(np.quantile(closest,.95))
    for layout in layouts:
        rgb=archive if layout.startswith('reserved-raises') else archive/layout
        manifest=rgb/'vitpose/boxes.json'
        native=read(rgb/'vitpose/frozen.json')
        assert hashlib.sha256(manifest.read_bytes()).hexdigest()==native['manifest_sha256']
        expected={r['case']:r['sha256'] for r in read(manifest) if r['view']=='direct'}
        detections={r['case']:r['poses'][0] for r in native['rows'] if r['view']=='direct'}
        for key,metadata in read(bank/layout/'images.json').items():
            if 'raise_sources' in model:
                source=read(bank/layout/metadata['clip']/'capture/scene.json')['source']
                assert source.get('sha256',source.get('source_sha256')) not in model['raise_sources'].tolist()
            image_path=rgb/(key+'.jpg')
            assert hashlib.sha256(image_path.read_bytes()).hexdigest()==expected[key]
            person=detections[key]
            row=dict(layout=layout,**metadata,key=key,raw=None,refined=None,gated=None)
            if person['scores'][10]>=.2:
                mark=np.array(person['points'][10])
                crop=patch(cv2.imread(str(image_path)),mark)
                d=distances(crop[None],model['support'])
                offset=np.exp(-d/model['bandwidth'])@model['alpha']
                row.update(raw=mark.tolist(),refined=(mark+offset[0]).tolist())
                row['gated']=row['refined'] if d.min()<=threshold else row['raw']
                row['nearest_distance']=float(d.min())
            rows.append(row)
(folder/'camera-transfer-pixels.json').write_text(json.dumps(dict(calibration_wave=453,threshold=threshold,weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),rows=rows))+'\n')

results=[]
for layout in layouts:
    for clip in sorted({r['clip'] for r in rows if r['layout']==layout}):
        cap=bank/layout/clip/'capture'
        cameras={(s['tick'],s['view']):resize@np.array(s['K'])@np.array(s['world_to_camera_cv'])[:3]
                 for s in read(cap/'scene.json')['shots']}
        selected={(r['tick'],r['view']):r for r in rows if r['layout']==layout and r['clip']==clip}
        truth=np.load(cap/'mesh.npz')['xyz'][:,0,21]
        views=('front','orbit')
        targets={v:.75*np.load(cap/(v+'-targets.npy'))[:,0,21]-.125 for v in views}
        for tick in sorted({t for t,v in selected}):
            cams=[cameras[tick,v] for v in views]
            exact=triangulate(list(zip(cams,[targets[v][tick] for v in views])))
            assert np.linalg.norm(exact-truth[tick])<1e-5
            row=dict(layout=layout,clip=clip,tick=tick)
            for method in ('raw','refined','gated'):
                pixels=[selected[tick,v][method] for v in views]
                row[method]=None
                if any(p is None for p in pixels): continue
                xyz=triangulate(list(zip(cams,pixels)))
                if xyz is None: continue
                projected=[m@np.append(xyz,1) for m in cams]
                residual=max(np.linalg.norm(q[:2]/q[2]-p) for q,p in zip(projected,pixels))
                row[method]=dict(error_cm=float(100*np.linalg.norm(xyz-truth[tick])),accepted=bool(residual<=3))
            results.append(row)
summary={}
for layout in layouts:
    subset=[r for r in results if r['layout']==layout]
    summary[layout]=dict(pairs=len(subset))
    for method in ('raw','refined','gated'):
        accepted=[r[method]['error_cm'] for r in subset if r[method] and r[method]['accepted']]
        summary[layout][method]=dict(accepted=len(accepted),within_5cm=sum(e<=5 for e in accepted))
(folder/'camera-transfer-scores.json').write_text(json.dumps(dict(summary=summary,rows=results),indent=2)+'\n')
print(json.dumps(summary,indent=2))
