"""Audit retained stereo images, camera labels, and the half-speed realized trial."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

here = Path(__file__).resolve().parent
report = json.loads((here/'composed-half-speed/results.json').read_text())
row = next(r for r in report['trials'] if r['build'] == 'longer torso')
folder = here.parents[1]/row['trial']
views = folder/'blender-views'
calibration = json.loads((views/'calibration-and-joints.json').read_text())
with np.load(folder/'motion.npz') as motion:
    np.testing.assert_array_equal(motion['time_s'], calibration['time_s'])
    world = motion['positions_y_up'][:,:,[0,2,1]].copy()
world[:,:,1] *= -1
systems = []
summary = {}
for name, data in calibration['views'].items():
    clip = np.array(data['projection']) @ np.array(data['world_to_camera'])
    pixels = np.array(data['pixels'])
    ndc = (pixels/320-.5)*[2,-2]
    systems.extend([ndc[:,:,i,None]*clip[3]-clip[i] for i in range(2)])
    digest = hashlib.sha256()
    directory = views/name
    assert len(list(directory.glob('rgb-*.png'))) == len(world)
    hits = 0
    for frame, wrist in enumerate(pixels[:,21],1):
        file = directory/f'rgb-{frame:04}.png'
        digest.update(file.read_bytes())
        with Image.open(file) as im:
            assert im.size == (320,320)
            rgb = np.asarray(im.convert('RGB'), dtype=int)
        x,y = wrist.astype(int)
        hits += int(np.abs(rgb[y,x]-rgb[0,0]).max() > 12)
    assert hits == len(world)
    summary[name] = dict(images=len(world), rgb_sequence_sha256=digest.hexdigest(),
                         wrist_pixels_above_background_threshold=hits,
                         projection_error_px=data['max_projection_error_px'])
_, _, vh = np.linalg.svd(np.stack(systems, axis=-2))
h = vh[:,:,-1]
xyz = h[:,:,:3]/h[:,:,3:4]
error = np.linalg.norm(xyz-world, axis=2)
assert error.max() < .00001
result = dict(trial=row['trial'], sample_hz=50, views=summary, projected_joint_samples=int(error.size*len(summary)),
              max_triangulation_error_m=float(error.max()), sole_surfaces=calibration['sole_surfaces'],
              calibration_sha256=hashlib.sha256((views/'calibration-and-joints.json').read_bytes()).hexdigest(),
              realized_motion_sha256=hashlib.sha256((folder/'motion.npz').read_bytes()).hexdigest(),
              scope='Triangulated Blender projection labels checked against MuJoCo positions. RGB check samples the labeled wrist pixel for foreground contrast.')
(here/'composed-half-speed/stereo-verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
