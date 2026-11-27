"""Evaluate the deployed single-frame observer on synthetic waves without wrist seeds."""
import argparse
import subprocess
import tempfile
import shutil
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root/'evidence/page10'), str(root/'observer/single_view')]
from replay_pose_service import infer
from triangulate import reconstruct

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--vitpose', action='store_true', help='Run the staged ViTPose model with the entire image as its person box.')
parser.add_argument('--wave',type=int,choices=(420,451,453,481),default=420)
parser.add_argument('--short-tracks', action='store_true', help='Fuse five consecutive detector seeds tracked to the current frame. Requires a frozen detector run.')
parser.add_argument('--forearm-offset', action='store_true', help='Apply a wrist landmark offset fitted on wave 420 to ViTPose on wave 451.')
args = parser.parse_args()
if args.forearm_offset and (args.wave != 451 or not args.vitpose or args.short_tracks):
    parser.error('--forearm-offset requires --wave 451 --vitpose without --short-tracks')
name = 'vitpose-full-frame' if args.vitpose else 'phone-detector'
folder = root/f'dataset/wave-{args.wave}-dropouts'
folder.mkdir(exist_ok=True)
movie = root/'site/10/wave-420-two-views-50hz.mp4'
if args.wave != 420:
    movie = root/f'evidence/page10/wave-{args.wave}-50hz.mp4'
trial = root/f'motiongpt/standing-set/candidates/right-wave-261125{args.wave}/standing-controller-50hz-d450'
views = ('front','oblique')
video = cv2.VideoCapture(str(movie))
assert video.get(cv2.CAP_PROP_FPS) == 50
rows = []
images = []
while True:
    ok, frame = video.read()
    if not ok:
        break
    assert frame.shape == (640,320,3)
    for view, crop in zip(views, np.split(frame,2)):
        ok, jpeg = cv2.imencode('.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY,90])
        assert ok
        images.append(jpeg.tobytes())
        rows.append(dict(frame=(len(rows)//2),view=view, jpeg_sha256=hashlib.sha256(images[-1]).hexdigest()))
video.release()
assert len(images)=={420:460,451:900,453:720,481:880}[args.wave]
if args.forearm_offset:
    def load_arms(directory):
        native = json.loads((directory/'vitpose-full-frame-native.json').read_text())
        arms=[]
        for row in native['rows']:
            pose, = row['poses']
            elbow,wrist=np.array(pose['points'])[[8,10]]
            arms.append((row['view'],row['tick'],elbow,wrist,min(np.array(pose['scores'])[[8,10]])))
        return arms

    train_folder=root/'dataset/wave-420-dropouts'
    train_cal= root/'motiongpt/standing-set/candidates/right-wave-261125420/standing-controller-50hz-d450/blender-views/calibration-and-joints.json'
    ref=json.loads(train_cal.read_text())['views']
    def basis(elbow,wrist):
        dx,dy=wrist-elbow
        return np.array([[dx,-dy],[dy,dx]])

    matrices=[]
    offsets=[]
    for view,frame,elbow,wrist,confidence in load_arms(train_folder):
        if confidence>=.2:
            matrices.append(basis(elbow,wrist))
            offsets.append(np.array(ref[view]['pixels'][frame][21])-wrist)
    weights=np.linalg.lstsq(np.vstack(matrices),np.concatenate(offsets),rcond=None)[0]
    name+='-forearm-offset'
    (folder/f'{name}-weights.json').write_text(json.dumps(dict(train_wave=420,samples=len(offsets),weights=weights.tolist()))+'\n')
    for row,(view,frame,elbow,wrist,confidence) in zip(rows,load_arms(folder),strict=True):
        assert (view,frame)==(row['view'],row['frame'])
        row['wrist_px']=(wrist+basis(elbow,wrist)@weights).tolist() if confidence>=.2 else None
elif args.short_tracks:
    from wrist_patch import track
    frozen=json.loads((folder/f'{name}-observations.json').read_text())
    assert frozen['movie_sha256']==hashlib.sha256(movie.read_bytes()).hexdigest()
    for row,source in zip(rows,frozen['rows'],strict=True):
        assert row['jpeg_sha256']==source['jpeg_sha256']
    for view in views:
        selected=[i for i,r in enumerate(rows) if r['view']==view]
        frames=[cv2.imdecode(np.frombuffer(images[i],np.uint8),cv2.IMREAD_COLOR) for i in selected]
        proposals=[[] for _ in selected]
        for start,i in enumerate(selected):
            seed=frozen['rows'][i]['wrist_px']
            if seed is None:
                continue
            for offset,step in enumerate(track(frames[start:start+5],seed,True)):
                proposals[start+offset].append(step['xy'])
        for i,votes in zip(selected,proposals):
            rows[i]['wrist_px']=np.median(votes,axis=0).tolist() if votes else None
            rows[i]['votes']=len(votes)
    name+='-five-frame-tracks'
elif args.vitpose:
    native = root/'motiongpt/ensemble-pilot/carry-evidence/proportions/stereo/vitpose/infer.py'
    remote = f'dancecoach-vision/wave{args.wave}-full-frame'
    with tempfile.TemporaryDirectory() as temp:
        stage = Path(temp)
        (stage/'rgb').mkdir()
        manifest = []
        for row, image in zip(rows, images):
            filename = f"{row['view']}-{row['frame']:03d}.jpg"
            (stage/'rgb'/filename).write_bytes(image)
            manifest.append(dict(case=f'wave{args.wave}',view=row['view'],tick=row['frame'],path=filename,
                                 sha256=row['jpeg_sha256'],boxes=[[0,0,320,320]]))
        (stage/'boxes.json').write_text(json.dumps(manifest))
        shutil.copy(native,stage/'infer.py')
        subprocess.run(['rsync','-rt',str(stage)+'/','llm-60:'+remote+'/'],check=True)
        subprocess.run(['ssh','llm-60',f'cd {remote} && PYTHONPATH=$HOME/dancecoach-vision/deps ~/DanceMotion-Kimodo-Pilot/.venv/bin/python infer.py ../point-tracking/detector/torso/box/vitpose/model'],check=True)
        frozen = folder/'vitpose-full-frame-native.json'
        subprocess.run(['scp','llm-60:'+remote+'/predictions.json',str(frozen)],check=True)
        pred = json.loads(frozen.read_text())
        assert pred['manifest_sha256'] == hashlib.sha256((stage/'boxes.json').read_bytes()).hexdigest()
    for row, observed in zip(rows,pred['rows'],strict=True):
        assert (row['view'],row['frame']) == (observed['view'],observed['tick'])
        person, = observed['poses']
        row['wrist_px'] = person['points'][10] if person['scores'][10]>=.2 else None
else:
    for row,reply in zip(rows,infer(images),strict=True):
        assert 'error' not in reply and reply['size']==[320,320]
        row['reply']=reply
        point = reply['points'].get('right_wrist')
        row['wrist_px'] = (320*np.asarray(point)).tolist() if point else None
(folder/f'{name}-observations.json').write_text(json.dumps(dict(movie_sha256=hashlib.sha256(movie.read_bytes()).hexdigest(),rows=rows))+'\n')

cal=json.loads((trial/'blender-views/calibration-and-joints.json').read_text())['views']
points={}
scores={}
for view in views:
    xy=np.array([r['wrist_px'] or [np.nan,np.nan] for r in rows if r['view']==view])
    err=np.linalg.norm(xy-np.array(cal[view]['pixels'])[:,21],axis=1)
    # Exclude seed frame for comparison with earlier trackers. Frame 28 follows front track loss.
    scores[view]=dict(available=int(np.isfinite(err[1:]).sum()),within_5px=int((err[1:]<=5).sum()),
                      after_patch_loss_within_5px=int((err[28:]<=5).sum()))
    if args.wave != 420:
        del scores[view]['after_patch_loss_within_5px']
    points[view]=xy
paired=np.flatnonzero(np.isfinite(points['front']+points['oblique']).all(axis=1)&(np.arange(len(rows)//2)>0))
xyz=reconstruct({v:p[paired] for v,p in points.items()},cal)
valid=np.ones(len(paired),bool)
for view in views:
    camera=cal[view]
    matrix=np.array(camera['projection'])@camera['world_to_camera']
    clip=xyz@matrix[:,:3].T+matrix[:,3]
    pixels=(1+clip[:,:2]/clip[:,3:4]*[1,-1])*np.array(camera['resolution'])/2
    valid &= (clip[:,3]>0)&(np.linalg.norm(pixels-points[view][paired],axis=1)<=3)
with np.load(trial/'motion.npz') as motion:
    target=motion['positions_y_up'][paired,21][:,[0,2,1]]*[1,-1,1]
error=100*np.linalg.norm(xyz-target,axis=1)
scores['stereo']=dict(paired=len(paired),accepted=int(valid.sum()),within_5cm=int((valid&(error<=5)).sum()),
                      after_patch_loss_within_5cm=int((valid&(error<=5)&(paired>=28)).sum()))
if args.wave != 420:
    del scores['stereo']['after_patch_loss_within_5cm']
np.savez_compressed(folder/f'{name}-stereo.npz',frames=paired,xyz_m=xyz,accepted=valid,error_cm=error)
(folder/f'{name}-scores.json').write_text(json.dumps(scores,indent=2)+'\n')
print(scores)
