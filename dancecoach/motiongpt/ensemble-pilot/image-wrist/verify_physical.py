"""Verify each training view and publish the fitted-model and data bundles."""
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import numpy as np
from PIL import Image

here=Path(__file__).resolve().parent
scene=here.parent/'physical-training-scenes/size-six'
folder=scene/'blender-shared'
output=here/'physical'
site=here.parents[2]/'site/6/ensemble-views/transfer'
manifest=json.loads((scene/'scene.json').read_text())
capture=json.loads((folder/'report.json').read_text())
assert manifest['tracks']==capture['tracks']
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

assert manifest['world_sha256']==digest(scene/'world-motion.npz')
with np.load(scene/'world-motion.npz') as data:
    pos=data['positions_y_up']
    times=data['time_s']
assert np.allclose(np.diff(times),.02)
for i,track in enumerate(manifest['tracks']):
    path=here.parents[1]/track['realized_path']
    assert digest(path)==track['realized_file_sha256']
    with np.load(path) as d:
        np.testing.assert_array_equal(pos[:,i],d['positions_y_up'][:len(times)]+track['translation_m'])
world=pos[..., [0,2,1]]*[1,-1,1]
peak=0.
count=0
for shot in capture['shots']:
    path=folder/shot['path']
    assert digest(path)==shot['sha256']
    with Image.open(path) as image:
        assert image.size==(640,480)
        image.verify()
    view,tick=shot['view'],shot['tick']
    assert shot['time_s']==times[tick]
    with np.load(folder/(view+'.npz')) as labels:
        i,=np.flatnonzero(labels['ticks']==tick)
        camera=np.array(shot['K'])@np.array(shot['world_to_camera_cv'])[:3]
        uv=world[tick]@camera[:,:3].T+camera[:,3]
        err=np.linalg.norm(uv[:,:,:2]/uv[:,:,2:]-labels['uv_px'][i],axis=-1)
        peak=max(peak,float(err.max()))
        count+=err.size
assert count==270*6*22 and peak<.001
split=json.loads((output/'split.json').read_text())
assert set(split['train']).isdisjoint(split['test']) and split['training_crops']==1600
record=dict(capture_images=len(capture['shots']),world_frames=len(times),joint_projections=count,
            max_projection_error_px=peak,tracks=manifest['tracks'],split=split,weights_sha256=digest(output/'weights.pt'),
            training_array_sha256=digest(output/'train.npz'),model_script_sha256=digest(here/'model.py'),
            optimizer_updates=1200,batch_size=48,seed=731)
(site/'physical-training.json').write_text(json.dumps(record,indent=2)+'\n')
with ZipFile(site/'actuated-wrist-model.zip','w',ZIP_DEFLATED) as z:
    for f in ('weights.pt','expected.npy','train.log','README.txt'):
        z.write(output/f,f)
    for f in ('model.py','example.npz'):
        z.write(here/f,f)
    z.write(site/'physical-training.json','physical-training.json')
with ZipFile(site/'actuated-wrist-training.zip','w',ZIP_DEFLATED) as z:
    for f in sorted(scene.rglob('*')):
        if f.is_file():z.write(f,f.relative_to(scene.parent))
    z.write(output/'train.npz','train.npz')
print('Verified',count,'projections; max residual',peak)
