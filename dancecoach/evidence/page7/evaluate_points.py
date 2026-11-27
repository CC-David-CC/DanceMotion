"""Isolate the RGB tracker, freeze its output, then load evaluation frames."""
import argparse
import hashlib,json,shutil,subprocess,tempfile
from pathlib import Path
import numpy as np

out=Path(__file__).resolve().parent
root=out.parents[2]
rows=json.loads((out/'right-leg-views.json').read_text())
parser=argparse.ArgumentParser()
parser.add_argument('--full', action='store_true')
parser.add_argument('--motion-prior', action='store_true')
args=parser.parse_args()
prefix='rgb-full' if args.full else 'rgb'
if args.motion_prior:
    prefix += '-motion'
if args.full:
    source=root/'data/occlusion_step61'
    assets=json.loads((source/'artifacts.json').read_text())['items']
    observations=json.loads((source/'observations.json').read_text())['items']
    by_name={Path(assets[o['image_asset_id']]['path']).name:assets[o['image_asset_id']] for o in observations}
    rows=[]
    for frame in range(701,798,4):
        images=[]
        for cam in ('camera_occlusion_001','room_SE'):
            asset=by_name[f'{cam}_{frame:06}.png']
            images.append(dict(camera=cam,**asset))
        rows.append(dict(frame=frame,images=images))
people=['dancer_001' ,'dancer_002']
def pelvis(frame,camera):
    step=59 if camera=='room_SE' else (60 if frame in (701,749,797) else 61)
    views=json.loads((root/f'data/occlusion_step{step}/evidence_{frame:06}.json').read_text())['views']
    view=next(v for v in views.values() if v['camera_id']==camera)
    points={r['person_id']:r['original_projection']['pixel_xy'] for r in view['joint_queries'] if r['joint']=='pelvis'}
    return [points[id] for id in people]

with tempfile.TemporaryDirectory() as tmp:
    inputs=Path(tmp)
    seeds={}
    for i,row in enumerate(rows):
        for asset in row['images']:
            cam=asset['camera']
            if i==0: seeds[cam]=pelvis(row['frame'],cam)
            assert hashlib.sha256((root/asset['path']).read_bytes()).hexdigest()==asset['sha256']
            shutil.copyfile(root/asset['path'],inputs/f'{cam}-{i}.png')
    (inputs/'seeds.json').write_text(json.dumps(seeds))
    result=subprocess.check_output(['bwrap','--unshare-all','--die-with-parent','--clearenv','--ro-bind','/usr','/usr','--symlink','usr/lib','/lib','--symlink','usr/lib64','/lib64','--ro-bind','/etc/alternatives','/etc/alternatives','--ro-bind','/etc/ld.so.cache','/etc/ld.so.cache','--dev','/dev','--proc','/proc','--ro-bind',tmp,'/inputs','--ro-bind',str(out/'track_points.py'),'/track.py','/usr/bin/python3','-B','/track.py', *(['--motion-prior'] if args.motion_prior else [])])
(out/f'{prefix}-predictions.json').write_bytes(result)
report={}
for cam,frames in json.loads(result).items():
    errors=[];hold=[]
    for row,pred in zip(rows[1:],frames,strict=True):
        truth=np.array(pelvis(row['frame'],cam))
        errors.append(np.linalg.norm(pred-truth,axis=1).round(2).tolist())
        hold.append(np.linalg.norm(seeds[cam]-truth,axis=1).round(2).tolist())
    report[cam]=dict(error_px_by_frame_and_person=errors,stationary_baseline_px=hold)
record=dict(frames=[r['frame'] for r in rows[1:]],person_order=people,initialization=f"Two labeled simulator pelvis projections per view at frame {rows[0]['frame']}",prediction_sha256=hashlib.sha256(result).hexdigest(),results=report)
(out/f'{prefix}-score.json').write_text(json.dumps(record,indent=2)+'\n')
print(report)
