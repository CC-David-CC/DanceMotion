"""Compare visible ankle-lift durations from two calibrated RGB streams per attempt at 5 Hz."""
import json
from pathlib import Path
import re
import subprocess

import numpy as np

base=Path(__file__).resolve().parent
out=base/'ankle-retry'
sources=[base/'ankle-constrained/left',base/'prompted-transfer-control/left-dwell-retry/skinned-views']
cameras=('front','oblique')
for slot,source in zip(('left','right'),sources):
    for camera in cameras:
        dest=out/slot/camera
        dest.mkdir(exist_ok=True,parents=True)
        for path in sorted((source/camera).glob('frame-*.png')):
            index=int(re.fullmatch(r'frame-(\d+)\.png',path.name).group(1))
            if (index-1)%10==0:
                link=dest/path.name
                if link.exists():
                    assert link.samefile(path)
                else:
                    link.hardlink_to(path)
# Only the four camera matrices are used during reconstruction.
cal=json.loads((base/'balance-left-1-views/blender-views/calibration-and-joints.json').read_text())['views']
matrices=[np.asarray(cal[k]['projection'])@cal[k]['world_to_camera'] for k in cameras]
subprocess.run(['bash',str(base/'observe_recovery.sh'),'--tracked','retry'],check=True)
matrix_path=out/'camera-matrices.json'
matrix_path.write_text(json.dumps([m.tolist() for m in matrices])+'\n')
# Reconstruct in an isolated process with no access to reference poses or event records.
import tempfile
with tempfile.TemporaryDirectory() as scratch:
    env=Path(scratch)/'env'
    subprocess.run(['uv','venv','--python','/usr/bin/python3',str(env)],check=True)
    subprocess.run(['uv','pip','install','--offline','--link-mode','copy','--python',str(env/'bin/python'),'numpy'],check=True)
    target=Path(scratch)/'output'
    target.mkdir()
    command=['bwrap','--unshare-all','--die-with-parent','--clearenv','--ro-bind','/usr','/usr',
             '--symlink','usr/lib','/lib','--symlink','usr/lib64','/lib64','--ro-bind',str(env),'/env',
             '--ro-bind',str(matrix_path),'/cameras.json','--ro-bind',str(out/'tracked-recovery-ankle-predictions.json'),'/predictions.json',
             '--ro-bind',str(base/'stereo_ankles.py'),'/stereo_ankles.py','--ro-bind',str(base/'recover_lift_intervals.py'),'/recover.py',
             '--bind',str(target),'/output','--proc','/proc','--dev','/dev','/env/bin/python','/recover.py']
    subprocess.run(command,check=True)
    (out/'answer.json').write_bytes((target/'answer.json').read_bytes())
