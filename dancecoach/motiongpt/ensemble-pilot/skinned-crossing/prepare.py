from pathlib import Path
import json,sys,re
import numpy as np
here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root.parent))
from cesium_skin import faces,skin

for case,sub in [('travel','travel-scenes/travel-two'),('orbit','crossing-scenes/orbit-two')]:
    folder=root/sub
    source=folder/'blender-shared'
    report=json.loads((source/'report.json').read_text())
    out=here/case
    out.mkdir(exist_ok=True)
    with np.load(folder/'world-motion.npz') as f:
        xyz=f['positions_y_up'][...,[0,2,1]]*[1,-1,1]
        times=f['time_s']
    scales=[]
    for actor in report['tracks']:
        match=re.search(r'body([\d.]+)-',actor['source'])
        scales.append(float(match[1]) if match else 1.)
    verts=np.array([[skin(pose,scale) for pose,scale in zip(poses,scales,strict=True)] for poses in xyz],dtype='float32')
    assert np.isfinite(verts).all()
    np.savez_compressed(out/'mesh.npz',vertices=verts,faces=faces,xyz=xyz)
    for v in ('front','orbit'):
        with np.load(source/(v+'.npz')) as ref:
            np.save(out/(v+'-targets.npy'),ref['uv_px'])
    shots=[{k:s[k] for k in ('view','tick','time_s','K','world_to_camera_cv')} for s in report['shots']]
    assert all(abs(s['time_s']-times[s['tick']])<1e-7 for s in shots)
    (out/'scene.json').write_text(json.dumps(dict(materials=report['materials'],tracks=report['tracks'],scales=scales,
        source_sha256=report['source_sha256'],width=report['width'],height=report['height'],shots=shots)))
