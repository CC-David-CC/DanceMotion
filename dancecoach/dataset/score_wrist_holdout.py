"""Run ViTPose and the frozen patch refiner on paired wave 482 captures."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import cv2
import numpy as np

from refine_wrist_patches import root, patch, distances
sys.path.insert(0,str(root/'motiongpt/ensemble-pilot'))
from triangulation import triangulate

folder=root/'dataset/wrist-patch-refiner/held-out-wave-482'
protocol=json.loads((folder/'protocol.json').read_text())
weights=folder.parent/'mixed-mirrored/model.npz'
assert hashlib.sha256(weights.read_bytes()).hexdigest()==protocol['weights_sha256']
stage=folder/'inference'
(stage/'rgb').mkdir(parents=True,exist_ok=True)
manifest=[]
layouts=('studio','low-high')
views=('front','orbit')
for layout in layouts:
    cap=folder/layout/'capture'
    for row in json.loads((cap/'capture.json').read_text()):
        view,tick=row['view'],row['tick']
        path=cap/view/f'{tick:04}.png'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
        im=cv2.resize(cv2.imread(str(path)),(480,360),interpolation=cv2.INTER_AREA)
        name=f'{layout}-{view}-{tick:03}.jpg'
        assert cv2.imwrite(str(stage/'rgb'/name),im,[cv2.IMWRITE_JPEG_QUALITY,90])
        b,g,r=cv2.imread(str(stage/'rgb'/name)).astype(int).transpose(2,0,1)
        y,x=np.where((r-g>22)&(r-b>15))
        boxes=[]
        if len(x)>100:
            x0,x1=np.percentile(x,[.5,99.5])
            y0,y1=np.percentile(y,[.5,99.5])
            w,h=x1-x0,y1-y0
            boxes=[[x0-.12*w,y0-.12*h,1.24*w,1.24*h]]
        manifest.append(dict(case=layout,view=view,tick=tick,path=name,boxes=boxes,
                             sha256=hashlib.sha256((stage/'rgb'/name).read_bytes()).hexdigest()))
assert len(manifest)==48
(stage/'boxes.json').write_text(json.dumps(manifest))
native=root/'motiongpt/ensemble-pilot/carry-evidence/proportions/stereo/vitpose/infer.py'
shutil.copy(native,stage/'infer.py')
remote='dancecoach-vision/wave482-studio-low-high'
subprocess.run(['rsync','-rt',str(stage)+'/','llm-60:'+remote+'/'],check=True)
subprocess.run(['ssh','llm-60',f'cd {remote} && HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONPATH=$HOME/dancecoach-vision/deps ~/DanceMotion-Kimodo-Pilot/.venv/bin/python infer.py ../point-tracking/detector/torso/box/vitpose/model'],check=True)
subprocess.run(['scp',f'llm-60:{remote}/predictions.json',str(folder/'native.json')],check=True)
native=json.loads((folder/'native.json').read_text())
assert native['manifest_sha256']==hashlib.sha256((stage/'boxes.json').read_bytes()).hexdigest()
pixels={}
with np.load(weights) as m:
    for row,item in zip(native['rows'],manifest,strict=True):
        key=tuple(row[k] for k in ('case','view','tick'))
        assert key==tuple(item[k] for k in ('case','view','tick'))
        pixels[key]=dict(raw=None,refined=None)
        if not row['poses']:continue
        p,=row['poses']
        if p['scores'][10]<protocol['confidence']:continue
        mark=np.array(p['points'][10])
        crop=patch(cv2.imread(str(stage/'rgb'/item['path'])),mark)
        correction=np.exp(-distances(crop[None],m['support'])/m['bandwidth'])@m['alpha']
        pixels[key]=dict(raw=mark.tolist(),refined=(mark+correction[0]).tolist())
(folder/'observations.json').write_text(json.dumps([dict(layout=k[0],view=k[1],tick=k[2],**v) for k,v in pixels.items()]))
resize=np.array([[.75,0,-.125],[0,.75,-.125],[0,0,1]])
results=[]
for layout in layouts:
    cap=folder/layout/'capture'
    shots=json.loads((cap/'scene.json').read_text())['shots']
    cams={(s['view'],s['tick']):resize@np.array(s['K'])@np.array(s['world_to_camera_cv'])[:3] for s in shots}
    truth=np.load(cap/'mesh.npz')['xyz'][:,0,21]
    exact={v:.75*np.load(cap/(v+'-targets.npy'))[:,0,21]-.125 for v in views}
    for t,target in enumerate(truth):
        assert np.linalg.norm(triangulate([(cams[v,t],exact[v][t]) for v in views])-target)<1e-5
        for method in ('raw','refined'):
            pairs=[(cams[v,t],pixels[layout,v,t][method]) for v in views]
            row=dict(layout=layout,tick=t,method=method,accepted=False,error_cm=None)
            xyz=triangulate(pairs) if all(p is not None for _,p in pairs) else None
            if xyz is not None:
                projections=[m@np.append(xyz,1) for m,_ in pairs]
                residual=max(np.linalg.norm(q[:2]/q[2]-p) for q,(_,p) in zip(projections,pairs))
                row.update(accepted=bool(residual<=protocol['maximum_reprojection_px']),error_cm=float(100*np.linalg.norm(xyz-target)))
            results.append(row)
(folder/'scores.json').write_text(json.dumps(results,indent=2)+'\n')
for layout in layouts:
    for method in ('raw','refined'):
        errors=[r['error_cm'] for r in results if r['layout']==layout and r['method']==method and r['accepted']]
        print(layout,method,len(errors),sum(e<=protocol['maximum_wrist_error_cm'] for e in errors))

# Show the same mid-sequence sample from all four cameras.
panel=np.zeros((2*398,2*480,3),np.uint8)
for i,layout in enumerate(layouts):
    for j,view in enumerate(views):
        t=protocol['samples']//2
        rgb=cv2.imread(str(stage/'rgb'/f'{layout}-{view}-{t:03}.jpg'))
        target=.75*np.load(folder/layout/'capture'/(view+'-targets.npy'))[t,0,21]-.125
        marks=pixels[layout,view,t]
        for p,color,r in ((target,(255,255,0),8),(marks['raw'],(40,155,255),5),(marks['refined'],(80,255,80),2)):
            if p is not None:
                cv2.circle(rgb,tuple(np.rint(p).astype(int)),r,color,1,cv2.LINE_AA)
        panel[398*i:398*i+360,480*j:480*(j+1)]=rgb
        cv2.putText(panel,f'{layout} / {view}',(12+480*j,385+398*i),cv2.FONT_HERSHEY_SIMPLEX,.65,(230,230,230),1,cv2.LINE_AA)
assert cv2.imwrite(str(folder/'matched-views.jpg'),panel)
