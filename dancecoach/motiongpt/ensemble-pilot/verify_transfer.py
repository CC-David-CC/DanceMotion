"""Check source placement and calibration, and package reproducible transfer evidence."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from PIL import Image

import sys
original_rig='--original-rig' in sys.argv
observer='original-observer' if original_rig else 'transfer-observer'
root=Path(__file__).resolve().parent
scene=root/'transfer-scenes/physical-six'
render=scene/('blender-original' if original_rig else 'blender-shared')
site=root.parents[1]/'site/6/ensemble-views/transfer'
if original_rig:site=site/'original'
site.mkdir(exist_ok=True,parents=True)
report=json.loads((render/'report.json').read_text())
scene_info=json.loads((scene/'scene.json').read_text())
assert report['tracks']==scene_info['tracks']
with np.load(scene/'world-motion.npz') as data:
    pos=data['positions_y_up']
    times=data['time_s']
    assert len(pos)==170 and np.allclose(np.diff(times),.02)
    for i,track in enumerate(report['tracks']):
        run=root.parent/'standing-set/candidates'/track['source']/'standing-controller-50hz-d450-world-arms2x/motion.npz'
        assert hashlib.sha256(run.read_bytes()).hexdigest()==track['realized_file_sha256']
        with np.load(run) as m:
            np.testing.assert_array_equal(pos[:,i],m['positions_y_up'][:len(pos)]+track['translation_m'])
world=pos[..., [0,2,1]]*[1,-1,1]
peak=0.
count=0
for shot in report['shots']:
    pic=render/shot['path']
    assert hashlib.sha256(pic.read_bytes()).hexdigest()==shot['sha256']
    with Image.open(pic) as image:
        assert image.size==(640,480)
        image.verify()
    view,tick=shot['view'],shot['tick']
    assert shot['time_s']==times[tick]
    camera=np.array(shot['K'])@np.array(shot['world_to_camera_cv'])[:3]
    projected=world[tick]@camera[:,:3].T+camera[:,3]
    with np.load(render/(view+'.npz')) as labels:
        i,=np.flatnonzero(labels['ticks']==tick)
        diff=np.linalg.norm(projected[:,:,:2]/projected[:,:,2:]-labels['uv_px'][i],axis=-1)
        count+=diff.size
        peak=max(peak,float(diff.max()))
assert count==5280 and peak<.001
summary=dict(images=len(report['shots']),tracks=len(report['tracks']),joint_projections=count,max_error_px=peak,
             source_fps=50,source_frames=len(times),distinct_native_trajectories=len({t['native_positions_sha256'] for t in report['tracks']}),
             note='Six independent MuJoCo trajectories placed in one scene. Inter-dancer dynamics were not simulated.')
(site/'verification.json').write_text(json.dumps(summary,indent=2)+'\n')
with ZipFile(site/'physical-six.zip','w',ZIP_DEFLATED) as archive:
    for path in [scene/'scene.json',scene/'world-motion.npz',*sorted(render.rglob('*'))]:
        if path.is_file():archive.write(path,path.relative_to(scene.parent))
    for path in sorted((root/observer).glob('*.json')):
        archive.write(path,'observer/'+path.name)
print(summary)
