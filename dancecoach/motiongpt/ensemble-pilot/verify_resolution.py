"""Validate the high-resolution images and labels against the paired original captures."""
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

root=Path(__file__).resolve().parent
site=root.parents[1]/'site/6/ensemble-views'
summary=[]
for scene in sorted((root/'scenes').glob('*-10')):
    low=scene/'blender'
    high=scene/'blender-640'
    original=json.loads((low/'report.json').read_text())
    enlarged=json.loads((high/'report.json').read_text())
    for key in ('scene','source_sha256','tracks','joints','world'):
        assert original[key]==enlarged[key]
    assert len(enlarged['shots'])==40
    max_error=0.
    for a,b in zip(original['shots'],enlarged['shots'],strict=True):
        for key in ('tick','time_s','view','path','world_to_camera_cv'):
            assert a[key]==b[key]
        np.testing.assert_allclose(np.diag([2.,2.,1.])@a['K'],b['K'],atol=.0001)
        path=high/b['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==b['sha256']
        with Image.open(path) as im:
            assert im.size==(640,480)
            im.verify()
        dest=site/scene.name/'640'/b['path']
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,dest)
    for view in ('front','side','diagonal','low','orbit'):
        with np.load(low/(view+'.npz')) as a,np.load(high/(view+'.npz')) as b:
            for key in ('ticks','joint_positions_world','first_surface_class','first_surface_owner','depth_m'):
                np.testing.assert_array_equal(a[key],b[key])
            error=float(np.linalg.norm(a['uv_px']*2-b['uv_px'],axis=-1).max())
            assert error<.001
            max_error=max(error,max_error)
    summary.append(dict(scene=scene.name,paired_images=40,max_rescaled_projection_difference_px=max_error,
                        source_sha256=enlarged['source_sha256']))
(site/'resolution-check.json').write_text(json.dumps(summary,indent=2)+'\n')
print(summary)
