"""Score camera-specific and stereo right wrist rise against the realized sized wave."""
import json

import numpy as np

from arm_size_benchmark import joints, rise, views
from benchmark import folder, standing
from triangulate import reconstruct

source = standing / 'candidates/right-wave-261125451'
results = {}
for trial in sorted(source.glob('*-body*-scaled-gains')):
    capture = trial / 'blender-views'
    cams = json.loads((capture/'calibration-and-joints.json').read_text())['views']
    with np.load(capture/'size-test/arm-length-checked-predictions.npz') as checked:
        frames, valid = checked['frame_indices'], checked['accepted']
        paired = {v:checked[v+'_pixels'][valid] for v in views}
    with np.load(trial/'motion.npz') as run:
        world = rise(run['positions_y_up'][frames][:,joints], [0,1,0])
    exact = {v:np.array(cams[v]['pixels'])[frames][:,joints] for v in views}
    np.testing.assert_allclose(rise(reconstruct(exact,cams),[0,0,1]),world,atol=.0001)
    stats = dict(frames=len(frames), stereo_accepted=int(valid.sum()))
    with np.load(capture/'size-test/arm-patch-predictions.npz') as independent:
        for view in views:
            estimated = rise(independent[view+'_pixels'], [0,-1])
            projected = rise(exact[view], [0,-1])
            stats[view]=dict(mean_abs_projected_error=float(abs(estimated-projected).mean()),
                             mean_abs_world_error_matched=float(abs(estimated[valid]-world[valid]).mean()))
    stereo = rise(reconstruct(paired,cams), [0,0,1])
    stats['stereo_mean_abs_world_error_matched']=float(abs(stereo-world[valid]).mean())
    results[trial.name]=stats
assert len(results)==2
(folder/'sized-wave-view-transfer.json').write_text(json.dumps(dict(
    units='Right wrist height above shoulder in same-side arm lengths. Single-view lengths and heights are projected.',
    sampling='5 Hz. Matched world errors use the same samples accepted by the stereo length filter.',
    trials=results),allow_nan=False,indent=2)+'\n')
