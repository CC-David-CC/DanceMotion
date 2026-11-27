"""Rebuild synchronized cameras for the upright hold excerpt from its physical trajectory."""
import argparse
import json
import shutil
import subprocess
import sys

import numpy as np
from score import here, digest

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--full',action='store_true')
parser.add_argument('--stance',choices=['left','right'],default='left')
parser.add_argument('--scale',type=float,default=1.)
args=parser.parse_args()
base='swing-pitch-pressure-level-flat-hips-brake-center-gated-results.json'
rows=json.loads((here/(('early-bilateral-landing-' if args.full else '')+base)).read_text())
row, = [r for r in rows if r['stance']==args.stance and r['scale']==args.scale]
folder = here.parents[1]/row['physics']['trial']
stem=f'balance-{args.stance}-{args.scale:g}'
out = here/(stem+'-views' if args.full else 'blender-hold')
if args.full:
    assert row['physics']['stance'][args.stance]['physics_pass']
elif args.stance!='left' or args.scale!=1:
    parser.error('Only the reference left trial has a historical excerpt')
out.mkdir(exist_ok=True)
src = folder/'motion.npz'
assert digest(src)==row['physics']['motion_sha256']
with np.load(src) as a:
    t=a['time_s']
    take=np.ones(len(t),dtype=bool) if args.full else (t>=7.2)&(t<=11.5)
    np.savez_compressed(out/'motion.npz',**{key:a[key][take] for key in
                        ('time_s','realized_qpos','positions_y_up','ground_normal_N_left_right_other')})
shutil.copyfile(folder/'actuated_model.xml',out/'actuated_model.xml')
report=dict(trial=row['physics']['trial'],rig_sha256=digest(out/'actuated_model.xml'),motion_source_sha256=digest(src),
            first_source_index=int(np.flatnonzero(take)[0]),frames=int(take.sum()),
            hold=row['physics']['stance'][args.stance]['qualified_hold'], scope='Complete authored recovery trial.' if args.full else 'Excerpt through touchdown. Full trial fell during recovery.')
(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
subprocess.run([sys.executable,str(here.parents[1]/'export_soles.py'),str(out)],check=True)
views=out/'blender-views'
with (out/'scene.log').open('w') as log:
    subprocess.run(['blender','-b','-t','2','--python-exit-code','1','-P',
                    str(here.parents[1]/'blender_standing_views.py'),'--',str(out)],stdout=log,stderr=log,check=True)
for name in ('front','oblique'):
    directory=views/name
    directory.mkdir(exist_ok=True)
    with (directory/'render.log').open('w') as log:
        subprocess.run(['blender','-b',str(views/f'{name}.blend'),'-t','2','-F','PNG',
                        '-o',str(directory/'frame-####'),'-a'],stdout=log,stderr=log,check=True)
    assert len(list(directory.glob('frame-*.png')))==report['frames']
subprocess.run(['ffmpeg','-v','error','-y','-framerate','50','-i',str(views/'front/frame-%04d.png'),
                '-framerate','50','-i',str(views/'oblique/frame-%04d.png'),'-filter_complex','hstack',
                '-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',
                str((here.parents[2]/'site/6'/(stem+'-two-views.mp4')) if args.full and args.scale==1 else (out/'two-views.mp4') if args.full else here.parents[2]/'site/6/upright-hold-two-views.mp4')],check=True)
