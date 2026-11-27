"""Inventory full multicamera balance captures and verify clocks against realized physics."""
import json
from pathlib import Path
import subprocess
import numpy as np
from score import here, digest

runs=[]
for run in json.loads((here/'recovery-audit.json').read_text()):
    folder=here/f"balance-{run['stance']}-{run['scale']:g}-views"
    viewdir=folder/'blender-views'
    cal=json.loads((viewdir/'calibration-and-joints.json').read_text())
    source=here.parents[1]/run['trial']/'motion.npz'
    assert digest(source)==run['motion_sha256']
    with np.load(source) as original, np.load(folder/'motion.npz') as clip:
        for key in clip.files:
            np.testing.assert_array_equal(clip[key],original[key])
        np.testing.assert_array_equal(cal['time_s'],clip['time_s'])
    expected=run['frames']
    views={}
    for name,v in cal['views'].items():
        pngs=sorted((viewdir/name).glob('frame-*.png'))
        assert [p.name for p in pngs]==[f'frame-{f:04d}.png' for f in range(1,expected+1)]
        assert np.asarray(v['pixels']).shape==(expected,22,2) and v['max_projection_error_px']<.01
        views[name]=dict(count=len(pngs),first_sha256=digest(pngs[0]),last_sha256=digest(pngs[-1]),
                         max_projection_error_px=v['max_projection_error_px'])
    assert set(views)=={'front','oblique'} and cal['sole_surfaces']['max_vertex_error_m']<1e-5
    video=(here.parents[2]/'site/6'/f"balance-{run['stance']}-1-two-views.mp4" if run['scale']==1
           else folder/'two-views.mp4')
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_streams','-of','json',str(video)]))['streams'][0]
    assert (int(probe['nb_frames']),probe['avg_frame_rate'],probe['width'],probe['height'])==(expected,'50/1',640,320)
    runs.append(dict(stance=run['stance'],scale=run['scale'],folder=folder.name,source_sha256=run['motion_sha256'],
                     calibration_sha256=digest(viewdir/'calibration-and-joints.json'),views=views,
                     sole_surfaces=cal['sole_surfaces'], paired_video_sha256=digest(video)))
(here/'recovery-capture-inventory.json').write_text(json.dumps(dict(scope='Development data: all builds, sides and views of this mirrored authored balance phrase belong to one performance family.',runs=runs),indent=2)+'\n')
