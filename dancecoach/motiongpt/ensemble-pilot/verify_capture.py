"""Audit calibrated renders against native world-space tracks and package the six captures."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZipFile,ZIP_DEFLATED

import numpy as np
from PIL import Image

root=Path(__file__).resolve().parent
site=root.parents[1]/'site/6/ensemble-views'
site.mkdir(exist_ok=True,parents=True)
scenes={}
counts=Counter()
errors=[]
with ZipFile(site/'captures.zip','w',ZIP_DEFLATED) as archive:
    for path in sorted((root/'scenes').iterdir()):
        capture=path/'blender'
        report=json.loads((capture/'report.json').read_text())
        spec=json.loads((path/'scene.json').read_text())
        assert report['tracks']==spec['tracks'] and report['source_sha256']==spec['world_sha256']
        with np.load(path/'world-motion.npz') as data:
            world=data['positions_y_up'][...,[0,2,1]]*[1,-1,1]
            times=data['time_s']
        samples=[]
        for view in ('front','side','diagonal','low','orbit'):
            with np.load(capture/(view+'.npz')) as records:
                shots=[s for s in report['shots'] if s['view']==view]
                ticks=records['ticks']
                assert len(shots)==len(set(ticks))==8
                matrices=[]
                for i,(shot,t) in enumerate(zip(shots,ticks,strict=True)):
                    assert t==shot['tick'] and times[t]==shot['time_s']
                    image=capture/shot['path']
                    assert hashlib.sha256(image.read_bytes()).hexdigest()==shot['sha256']
                    with Image.open(image) as im:
                        assert im.size==(320,240);im.verify()
                    np.testing.assert_allclose(records['joint_positions_world'][i],world[t],atol=1e-6)
                    k=np.asarray(shot['K']);m=np.asarray(shot['world_to_camera_cv']);matrices.append(m)
                    camera=world[t]@m[:3,:3].T+m[:3,3]
                    uv=(camera@k.T)[...,:2]/camera[...,2,None]
                    np.testing.assert_allclose(camera[...,2],records['depth_m'][i],atol=2e-5)
                    error=np.linalg.norm(uv-records['uv_px'][i],axis=-1)
                    assert np.max(error)<.002
                    errors.extend([error.max(),report['max_error_px']])
                    cls=records['first_surface_class'][i]
                    owner=records['first_surface_owner'][i]
                    person=np.arange(1,len(report['tracks'])+1)[:,None]
                    assert ((cls!=2)|(owner==person)).all()
                    assert ((cls!=3)|((owner!=person)&(owner>0)&(owner<=len(person)))).all()
                    counts.update(cls.ravel().tolist())
                    if view=='front':samples.append(dict(tick=int(t),time_s=shot['time_s']))
                    dest=site/path.name/shot['path']
                    dest.parent.mkdir(exist_ok=True,parents=True)
                    shutil.copyfile(image,dest)
                assert (np.max(np.abs(np.diff(matrices,axis=0)))>1e-5)==(view=='orbit')
        scenes[path.name]=samples
        for item in sorted(capture.rglob('*')):
            if item.is_file():archive.write(item,path.name+'/'+str(item.relative_to(capture)))
        for item in ('world-motion.npz','scene.json'):archive.write(path/item,path.name+'/'+item)
summary=dict(scenes=scenes,images=5*sum(map(len,scenes.values())),joint_records=sum(counts.values()),
             first_surface_counts={report['classes'][str(k)]:v for k,v in counts.items()},max_projection_error_px=max(errors))
assert (len(scenes),summary['images'],summary['joint_records'])==(6,240,24640)
(site/'index.json').write_text(json.dumps(summary,indent=2)+'\n')
print(summary['images'],summary['joint_records'],summary['first_surface_counts'],summary['max_projection_error_px'])
