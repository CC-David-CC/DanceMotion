"""Use the realized motion unchanged with the opposite oblique camera."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

here=Path(__file__).resolve().parent
root=here.parents[3]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--seeds',type=int,nargs='+',default=[420,451])
parser.add_argument('--angle',type=int,default=90)
parser.add_argument('--stride',type=int,default=1)
args=parser.parse_args()
for seed in args.seeds:
    trial=root/f'motiongpt/standing-set/candidates/right-wave-261125{seed}/standing-controller-50hz-d450'
    original=trial/'blender-views/calibration-and-joints.json'
    cameras=json.loads(original.read_text())['views']
    a=np.deg2rad(args.angle)
    co,si=np.cos(a),np.sin(a)
    rotate=np.array([[co,-si,0,0],[si,co,0,0],[0,0,1,0],[0,0,0,1]])
    slots={}
    for view,c in cameras.items():
        w2c=np.array(c['world_to_camera'])
        if view=='oblique':w2c=w2c@rotate.T
        slots[view]=dict(world_to_camera=w2c.tolist(),projection=c['projection'],resolution=c['resolution'])
    folder=here/(str(seed) if args.angle==90 else f'{seed}-angle{args.angle}')
    folder.mkdir(exist_ok=True)
    camera_path=folder/'cameras.json'
    camera_path.write_text(json.dumps(dict(views=slots,motion_sha256=digest(trial/'motion.npz'),
            original_calibration_sha256=digest(original),oblique_world_z_rotation_deg=args.angle,source_stride=args.stride),indent=2)+'\n')
    subprocess.run([sys.executable,str(root/'motiongpt/render_bend_skin.py'),'--trial',str(trial),'--output',str(folder/'capture.mp4'),
                    '--frames-dir',str(folder/'rgb'),'--plain','--stride',str(args.stride),'--calibration',str(camera_path)],check=True)
