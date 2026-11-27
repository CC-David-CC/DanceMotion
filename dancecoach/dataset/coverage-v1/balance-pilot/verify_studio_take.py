"""Verify studio frames against the calibrated, measured trajectory and export observer-only matrices."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

CAMERAS = ('Fixed','Moving','Side','RearDiagonal','LowDolly','HighPan','Handheld','WideOrbit')
STREAMS = {'Fixed':'A','LowDolly':'B','Side':'C'}


def verify(folder, output):
    studio = folder/'studio'
    manifest = studio/'capture-50hz.json'
    with np.load(folder/'geometry.npz') as geo:
        times, world = geo['time_s'], geo['xyz']
    np.testing.assert_allclose(times,np.arange(len(times))/50,atol=1e-10)
    expected = {(tick,name) for tick in range(len(times)) for name in CAMERAS}
    cal = {stream:{} for stream in STREAMS.values()}
    peak = 0.
    for row in json.loads(manifest.read_text()):
        tick,name = row['tick'],row['camera']
        expected.remove((tick,name))
        assert row['time_s']==times[tick] and row['image']==f'50hz/{name}/{tick:04d}.png'
        path = studio/row['image']
        assert sha256(path.read_bytes()).hexdigest()==row['sha256']
        with Image.open(path) as frame:
            assert frame.format=='PNG' and frame.size==(384,288)
            frame.verify()
        K,cv = np.asarray(row['K']),np.asarray(row['world_to_camera_cv'])[:3]
        coords = (world[tick] @ cv[:,:3].T + cv[:,3]) @ K.T
        assert (coords[:,2]>0).all()
        err = np.linalg.norm(coords[:,:2]/coords[:,2:] - row['joints_px'],axis=1).max()
        peak = max(peak,float(err),row['max_residual_px'])
        if name in STREAMS and tick%10==0:
            cal[STREAMS[name]][tick] = dict(K=K.tolist(),cv=cv.tolist())
    assert not expected and peak<.002
    assert (studio/'studio.blend').stat().st_size>0
    output.mkdir(exist_ok=True,parents=True)
    matrices = output/'observer-calibration.json'
    matrices.write_text(json.dumps(cal,separators=(',',':')))
    receipt = dict(frames_per_view=len(times),images=len(times)*len(CAMERAS),joints=world.shape[1],
                   max_projection_error_px=peak,manifest_sha256=sha256(manifest.read_bytes()).hexdigest(),
                   observer_calibration_sha256=sha256(matrices.read_bytes()).hexdigest())
    (output/'studio-verification.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    verify(args.folder,args.output)
