"""Render front and oblique views of a skinned MuJoCo trial or the three-build bend comparison."""
import argparse
from pathlib import Path
import json
import subprocess
import cv2
import numpy as np
from cesium_skin import asset,joints,heads,weights,faces,colors,names,skin

root = Path(__file__).resolve().parents[1]
suite = root/'motiongpt/standing-set'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--plain',action='store_true',help='Use solid clothing and skin colors on the same geometry.')
parser.add_argument('--frames-dir',type=Path,help='Retain lossless front and oblique RGB images labeled by source frame.')
markers=parser.add_mutually_exclusive_group()
markers.add_argument('--mark-right-wrist',action='store_true',help='Color a narrow band of mesh faces around the right wrist rest joint.')
markers.add_argument('--mark-right-hand',action='store_true',help='Color faces dominated by the named right hand skin weight magenta for anatomical tracing.')
parser.add_argument('--black-background',action='store_true',help='Match the RGB background of the skeletal balance renders.')
parser.add_argument('--trial',type=Path,help='Render a single actuated trial into paired front and oblique panels.')
parser.add_argument('--foot-rig',type=Path,help='Fit the foot skin to the verified MuJoCo rig and replay its saved joint positions.')
parser.add_argument('--output',type=Path)
parser.add_argument('--calibration',type=Path,help='Use the front and oblique cameras in this calibration file.')
parser.add_argument('--body-scale',type=float,default=1.0,help='Scale mesh girth and terminal lengths with the physical body.')
parser.add_argument('--stride',type=int,choices=(1,2,5,10),default=10,help='Source ticks per video frame at 50 Hz.')
parser.add_argument('--shirt-rgb',nargs=3,type=int,metavar=('R','G','B'),help='Override the plain shirt color (0–255).')
args=parser.parse_args()
if not np.isfinite(args.body_scale) or args.body_scale<=0:
    parser.error('--body-scale must be positive and finite')
if args.frames_dir:
    if not args.trial:
        parser.error('--frames-dir requires a single trial')
    for view in ('front','oblique'):
        (args.frames_dir/view).mkdir(parents=True,exist_ok=True)
plain=args.plain
shirt=[.22,.46,.67]
if args.shirt_rgb is not None:
    if not args.plain or not args.output or any(c<0 or c>255 for c in args.shirt_rgb):
        parser.error('--shirt-rgb requires --plain, --output and RGB components in 0–255')
    shirt=np.array(args.shirt_rgb)/255
if args.trial and not args.output:
    parser.error('--trial requires --output')
trials = [args.trial] if args.trial else sorted((suite/'candidates/stand-261125410').glob('*scaled-gains-bend'))
calibration = args.calibration or (args.trial/'blender-views/calibration-and-joints.json' if args.trial else
               next((suite/'raise-right').glob('*body0.9*/blender-views/calibration-and-joints.json')))
views = json.loads(calibration.read_text())['views']
view_transforms = {}
for view in ('front','oblique'):
    camera = views[view]
    transform = np.asarray(camera['world_to_camera'])
    if transform.ndim == 3:
        transform = transform[::args.stride]
    view_transforms[view] = np.asarray(camera['projection']) @ transform
poses = [np.load(p/'motion.npz')['positions_y_up'][::args.stride,:,[0,1,2]] for p in trials]
poses = [p[:,:,[0,2,1]]*np.array([1,-1,1]) for p in poses]

feet = None
if args.foot_rig:
    import hashlib
    import mujoco
    from fit_foot_skin import FootSkin
    if not args.trial:
        parser.error('--foot-rig requires --trial')
    expected = json.loads((args.trial/'report.json').read_text())['rig_sha256']
    if hashlib.sha256(args.foot_rig.read_bytes()).hexdigest() != expected:
        parser.error('Foot rig differs from the recorded trial rig')
    model = mujoco.MjModel.from_xml_path(str(args.foot_rig))
    feet = FootSkin(model)
    with np.load(args.trial/'motion.npz') as motion:
        qpos = motion['realized_qpos'][::args.stride]
    if qpos.shape != (len(poses[0]), model.nq):
        parser.error('Joint position samples do not match the pose sequence and rig')

if plain:
    palette = []
    for name in names:
        if 'leg_joint' in name:
            palette.append([.20,.22,.26])
        elif 'neck' in name or ('arm' in name and joints[name] in (18,19,20,21)):
            palette.append([.81,.61,.47])
        else:
            palette.append(shirt)
    colors = (weights @ np.array(palette))[faces].mean(axis=1)
if args.mark_right_hand or args.mark_right_wrist:
    hand = names.index('Skeleton_arm_joint_R__3_')
    owner = weights[faces].mean(axis=1).argmax(axis=1)
    colors = colors.copy()
    marked = owner == hand
    if args.mark_right_wrist:
        elbow = names.index('Skeleton_arm_joint_R__2_')
        axis = heads[hand]-heads[elbow]
        axis /= np.linalg.norm(axis)
        along = (asset['vertices'][faces].mean(axis=1)-heads[hand])@axis
        marked = np.isin(owner,[elbow,hand]) & (np.abs(along)<.018)
        if not marked.any():
            raise ValueError('Skin has no faces inside the requested wrist band.')
    colors[marked] = [1.,0.,1.]
out = args.output or root/'site/6'/('bend-human-plain.mp4' if plain else 'bend-human-mesh.mp4')
width=320*len(poses)
encoder = subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{width}x640','-r',str(50//args.stride),
                            '-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
for frame in range(len(poses[0])):
    canvas = np.empty((640,width,3),dtype=np.uint8)
    for col,seq in enumerate(poses):
        vertices = skin(seq[frame], args.body_scale, foot_vertices=feet.pose(qpos[frame]) if feet else None)
        triangles = vertices[faces]
        normals = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
        light = normals@np.array([.3,.7,.65])/np.maximum(np.linalg.norm(normals,axis=1),1e-12)
        paint = np.uint8(np.clip(255*colors*(.63+.37*light.clip(0,1)[:,None]),0,255)).tolist()
        for row,view in enumerate(('front','oblique')):
            transform = view_transforms[view]
            matrix = transform[frame] if transform.ndim == 3 else transform
            clip = vertices@matrix[:,:3].T+matrix[:,3]
            xy = clip[:,:2]/clip[:,3,None]
            pixels = ((xy*[1,-1]+1)*160).round().astype('int32')[faces]
            panel = np.full((320,320,3),0 if args.black_background else [188,195,201],np.uint8)
            for f in np.argsort(-clip[faces,3].mean(1)):
                cv2.fillConvexPoly(panel,pixels[f],paint[f])
            if args.frames_dir:
                path=args.frames_dir/view/f'frame-{1+frame*args.stride:04d}.png'
                if not cv2.imwrite(str(path),cv2.cvtColor(panel,cv2.COLOR_RGB2BGR)):
                    raise OSError(f'Could not save {path}')
            canvas[row*320:(row+1)*320,col*320:(col+1)*320] = panel
    encoder.stdin.write(canvas.tobytes())
encoder.stdin.close()
if encoder.wait():
    raise RuntimeError('Video encode failed')
