import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

here=Path(__file__).resolve().parent
root=here.parents[4]
protocol=json.loads((here/'protocol.json').read_text())
parser=argparse.ArgumentParser(description="Render the fixed and orbiting views of a measured trial.")
parser.add_argument('--trial',type=Path)
parser.add_argument('--folder',type=Path)
parser.add_argument('--base-calibration',type=Path,help='Reuse the camera rig of a separate capture.')
parser.add_argument('--body-scale',type=float,default=1.0)
args=parser.parse_args()
if bool(args.trial)!=bool(args.folder):parser.error('Supply --trial and --folder together.')
for seed in ([None] if args.trial else protocol['seeds']):
    trial=args.trial or root/f'motiongpt/standing-set/candidates/right-wave-261125{seed}/standing-controller-50hz-d450'
    motion=trial/'motion.npz'
    with np.load(motion) as m:
        times=m['time_s']
    phases=np.linspace(0,np.pi,len(times))
    angles=45*(1-np.cos(phases))
    rotation=np.repeat(np.eye(4)[None],len(times),axis=0)
    c,s=np.cos(np.deg2rad(angles)),np.sin(np.deg2rad(angles))
    rotation[:,0,0]=rotation[:,1,1]=c
    rotation[:,0,1]=-s
    rotation[:,1,0]=s
    calibration=args.base_calibration or trial/'blender-views/calibration-and-joints.json'
    source=json.loads(calibration.read_text())['views']
    views={}
    for v,cam in source.items():
        matrix=np.array(cam['world_to_camera'])
        if v=='oblique':matrix=matrix@rotation.transpose(0,2,1)
        views[v]=dict(projection=cam['projection'],world_to_camera=matrix.tolist(),resolution=cam['resolution'])
    folder=args.folder or here/str(seed)
    folder.mkdir(exist_ok=True)
    path=folder/'cameras.json'
    path.write_text(json.dumps(dict(trial=str(trial.resolve().relative_to(root)),skin_body_scale=args.body_scale,base_calibration_sha256=hashlib.sha256(calibration.read_bytes()).hexdigest(),views=views,time_s=times.tolist(),angle_deg=angles.tolist(),
        motion_sha256=hashlib.sha256(motion.read_bytes()).hexdigest()),separators=(',',':'))+'\n')
    for shirt,rgb in protocol['shirt_rgb'].items():
        out=folder/shirt
        out.mkdir(exist_ok=True)
        subprocess.run([sys.executable,str(root/'motiongpt/render_bend_skin.py'),'--trial',str(trial),
            '--output',str(out/'capture.mp4'),'--plain','--frames-dir',str(out/'rgb'),'--stride','1',
            '--calibration',str(path),'--body-scale',str(args.body_scale),'--shirt-rgb',*map(str,rgb)],check=True)
