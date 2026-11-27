"""Drop JPEG inputs before tracking and evaluate stereo wrist coverage on raise 471."""
import argparse
from pathlib import Path
import hashlib
import json
import sys

import cv2
import numpy as np
from wrist_patch import track

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'observer/single_view'))
from triangulate import reconstruct

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--predict-gap',action='store_true',help='Center the search after a gap using prior image velocity.')
parser.add_argument('--seed', type=int, default=471, help='Random seed for the missing-frame schedule.')
parser.add_argument('--wave', action='store_true', help='Test the same settings on the 320 px wave 420 movie.')
args=parser.parse_args()
predict_gap=args.predict_gap
prefix='dropout-wrist-velocity' if predict_gap else 'dropout-wrist'
if args.seed!=471:
    prefix+=f'-seed{args.seed}'
cameras, tracks, inputs, seeds = {}, {}, {}, {}
cv2.setNumThreads(2)
if args.wave:
    trial=here.parent/'motiongpt/standing-set/candidates/right-wave-261125420/standing-controller-50hz-d450'
    folder=here/'wave-420-dropouts'
    folder.mkdir(exist_ok=True)
    movie=here.parent/'site/10/wave-420-two-views-50hz.mp4'
    views=['front','oblique']
    cal=json.loads((trial/'blender-views/calibration-and-joints.json').read_text())
    video=cv2.VideoCapture(str(movie))
    assert video.get(cv2.CAP_PROP_FPS)==50
    for view in views:
        cameras[view]={k:cal['views'][view][k] for k in ('resolution','projection','world_to_camera')}
        seeds[view]=cal['views'][view]['pixels'][0][21]
        inputs[view]=[]
    while True:
        ok,image=video.read()
        if not ok:break
        assert image.shape==(640,320,3)
        inputs['front'].append(image[:320])
        inputs['oblique'].append(image[320:])
    video.release()
    assert len(inputs['front'])==len(cal['time_s'])==230
else:
    folder = here / 'raise-471-projections'
    saved = json.loads((folder/'wrist-patch-adaptive.json').read_text())['observations']
    views = ['cam-0488', 'cam-0662']
    for view in views:
        images = folder/'rgb-50hz-samples'/view
        cap = json.loads((images/'capture.json').read_text())
        w,h = cap['design']['resolution_px']
        assert cap['design']['path']=='stationary'
        cameras[view] = dict(resolution=[480,round(480*h/w)],projection=cap['projection'],
                             world_to_camera=cap['samples'][0]['world_to_camera'])
        inputs[view]=[images/Path(s['filename']).with_suffix('.jpg') for s in cap['samples']]
        assert [s['frame'] for s in cap['samples']]==list(range(1,271))
        seeds[view]=saved[view][0]['xy']
rng = np.random.default_rng(args.seed)
starts = [int(rng.integers(i,i+15)) for i in range(5,len(inputs[views[0]])-21,28)]
for view in views:
    files=inputs[view]
    for length in range(5):
        retained = [i for i in range(len(files)) if not any(s<=i<s+length for s in starts)]
        obs = track([files[i] for i in retained], seeds[view], True, retained if predict_gap else None)
        if length==0 and not args.wave:
            assert obs==saved[view]
        tracks[f'{view}_{length}'] = [dict(row,frame=i) for i,row in zip(retained,obs)]

frozen = folder/(prefix+'-tracks.json')
frozen.write_text(json.dumps(dict(starts=starts,opencv=cv2.__version__,tracks=tracks),separators=(',',':'))+'\n')
if args.wave:
    with np.load(trial/'motion.npz') as motion:
        np.testing.assert_allclose(motion['time_s'],cal['time_s'])
        truth=motion['positions_y_up'][:,21][:,[0,2,1]]*[1,-1,1]
    oracle=reconstruct({view:np.array(cal['views'][view]['pixels'])[:,21] for view in views},cameras)
    assert np.linalg.norm(oracle-truth,axis=1).max()<1e-5
else:
    truth=np.load(folder/'arm-projections.npz')['world_arm_xyz_m'][:,2]
cases=[]
trajectories={}
for primary,secondary in (views,views[::-1]):
    good_view={r['frame']:r['xy'] for r in tracks[f'{primary}_0']}
    for length in range(5):
        received={r['frame']:r['xy'] for r in tracks[f'{secondary}_{length}']}
        missing={i for s in starts for i in range(s,s+length)}
        for method in (('fresh',) if not length else ('fresh','hold','interpolate')):
            rows=[]
            for i in range(1,len(truth)):
                if i not in good_view:continue
                previous=following=i
                if i not in received:
                    if i not in missing or method=='fresh':continue
                    previous=max(k for k in received if k<i)
                    # Never use an estimate after the tracker has stopped, or beyond this burst.
                    if i-previous>length:continue
                    if method=='interpolate':
                        following=min((k for k in received if k>i),default=None)
                        if following is None or following-previous>length+1:continue
                    else:following=previous
                xy=np.array(received[previous])
                if following!=previous:
                    xy=xy+(np.array(received[following])-xy)*(i-previous)/(following-previous)
                rows.append((i,previous,following,xy))
            idx=np.array([r[0] for r in rows])
            pixels=dict(front=np.array([good_view[i] for i in idx]),oblique=np.array([r[3] for r in rows]))
            cams=dict(front=cameras[primary],oblique=cameras[secondary])
            xyz=reconstruct(pixels,cams)
            accepted=np.ones(len(idx),bool)
            for k,c in cams.items():
                matrix=np.asarray(c['projection'])@c['world_to_camera']
                clip=xyz@matrix[:,:3].T+matrix[:,3]
                projected=(1+clip[:,:2]/clip[:,3:4]*[1,-1])*np.asarray(c['resolution'])/2
                accepted &= (clip[:,3]>0)&(np.linalg.norm(projected-pixels[k],axis=1)<=3)
            err=100*np.linalg.norm(xyz-truth[idx],axis=1)
            key=f'{secondary}_{length}_{method}'
            trajectories[key]=np.column_stack((idx,[r[1] for r in rows],[r[2] for r in rows],xyz,accepted,err))
            omitted=np.isin(idx,list(missing))
            cases.append(dict(missing_camera=secondary,burst_frames=length,method=method,total_frames=len(truth)-1,
                tracker_last_frame=max(received),accepted=int(accepted.sum()),within_5cm=int((accepted&(err<=5)).sum()),
                missing_frames=len(missing),missing_accepted=int((omitted&accepted).sum()),
                missing_within_5cm=int((omitted&accepted&(err<=5)).sum()),
                max_accepted_error_cm=float(err[accepted].max()) if accepted.any() else None))
np.savez_compressed(folder/(prefix+'-trajectories.npz'),**trajectories)
report=dict(basis='Exact seed in each view, adaptive RGB patch tracking, supplied stationary calibration, 3 px reprojection gate.',
            recording='wave 420' if args.wave else 'raise 471',seed=args.seed, predict_gap=predict_gap, missing_starts=starts, fps=50,source_tracks_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),
            trajectory_columns=['frame','secondary_before','secondary_after','x_m','y_m','z_m','accepted','error_cm'],cases=cases)
(folder/(prefix+'-scores.json')).write_text(json.dumps(report,indent=2)+'\n')
