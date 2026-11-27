"""Fit two stationary phone cameras from locally exported DanceCoach board pairs.

uv run --with opencv-contrib-python-headless==4.11.0.86 python stereo_board.py \
    --square-mm 25 --output calibration.json pair-*.json
Measure one printed square edge. The last listed pair is reserved for evaluation.
"""
import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np

def board(square):
    return cv2.aruco.CharucoBoard((7,5),square,square*.72,
                                 cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))


def observe_pair(data,label):
    target=board(1.)
    detector=cv2.aruco.CharucoDetector(target)
    if data['format']!='dancecoach-calibration-pair-v1':
        raise ValueError('Expected a DanceCoach calibration pair')
    captures=data['cameras']
    if len(captures)!=2 or any(not np.isfinite(c['draw_ms']) or not np.isfinite(c['error_ms']) or c['error_ms']<0 for c in captures):
        raise ValueError('Invalid camera timestamps')
    if abs(captures[0]['draw_ms']-captures[1]['draw_ms'])+sum(c['error_ms'] for c in captures)>250:
        raise ValueError('Frame pair exceeds timing bound')
    corners=[]
    sizes=[]
    for i,c in enumerate(captures):
        if c['camera']!=i+1:raise ValueError('Unexpected camera order')
        buf=base64.b64decode(c['jpeg'].split(',',1)[1],validate=True)
        img=cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_GRAYSCALE)
        if img is None:raise ValueError('Invalid camera image')
        sizes.append(list(img.shape[::-1]))
        xy,ids,_,_=detector.detectBoard(img)
        corners.append(dict(zip(ids.ravel().tolist(),xy.reshape(-1,2))) if ids is not None else {})
    common=sorted(corners[0].keys() & corners[1].keys())
    if len(common)<6 or target.checkCharucoCornersCollinear(np.array(common,np.int32)):
        raise ValueError('Need six common noncollinear board corners; show more of the board in both cameras')
    return dict(label=label,room=data['room'],sources=[c.get('camera_source') for c in captures],
                frames=[c['frame'] for c in captures],sizes=sizes,ids=common,
                xy=[np.array([view[j] for j in common]).tolist() for view in corners])


def fit_observations(rows,square):
    if len(rows)<9:raise ValueError('Supply eight or more varied board poses plus one held-out pair')
    if not np.isfinite(square) or square<=0:raise ValueError('Square edge must be positive and finite')
    points=board(square).getChessboardCorners()
    objects,images=[],[[],[]]
    room,sources,sizes=[rows[0][k] for k in ('room','sources','sizes')]
    seen=[set(),set()]
    for row in rows:
        if row['room']!=room:raise ValueError('Expected pairs from the same room')
        if row['sources']!=sources:raise ValueError('Camera source changed across calibration pairs')
        if row['sizes']!=sizes:raise ValueError('Camera dimensions changed')
        objects.append(points[row['ids']].reshape(-1,1,3))
        for i in range(2):
            frame=row['frames'][i]
            if frame in seen[i]:raise ValueError('Reused camera frame')
            seen[i].add(frame)
            images[i].append(np.float32(row['xy'][i]).reshape(-1,1,2))
    fits=[cv2.calibrateCamera(objects[:-1],img[:-1],size,None,None) for img,size in zip(images,sizes)]
    (_,k1,d1,_,_),(_,k2,d2,_,_)=fits
    rms,_,_,_,_,rot,trans,_,_=cv2.stereoCalibrate(objects[:-1],images[0][:-1],images[1][:-1],
        k1,d1,k2,d2,sizes[0],flags=cv2.CALIB_FIX_INTRINSIC)
    ok,rvec,tvec=cv2.solvePnP(objects[-1],images[0][-1],k1,d1)
    if not ok:raise ValueError('Held-out board pose unavailable')
    r2=rot@cv2.Rodrigues(rvec)[0]
    pred=cv2.projectPoints(objects[-1],cv2.Rodrigues(r2)[0],rot@tvec+trans,k2,d2)[0].reshape(-1,2)
    err=np.linalg.norm(pred-images[1][-1].reshape(-1,2),axis=1)
    # Triangulate independently of the pose fitted to the held-out left image.
    rays=[cv2.undistortPoints(img[-1].reshape(-1,1,2),k,d).reshape(-1,2).T
          for img,k,d in zip(images,(k1,k2),(d1,d2))]
    h=cv2.triangulatePoints(np.eye(3,4),np.column_stack((rot,trans)),*rays)
    xyz=(h[:3]/h[3]).T
    held_points=objects[-1].reshape(-1,3)
    edges=np.triu(np.isclose(np.linalg.norm(held_points[:,None]-held_points,axis=2),square),k=1)
    edge_lengths=np.linalg.norm(xyz[:,None]-xyz,axis=2)[edges]
    return dict(room=room,square_mm=square,training_pairs=[row['label'] for row in rows[:-1]],
        camera_sources=sources,camera_sizes_wh=sizes,intrinsics=[k1.tolist(),k2.tolist()],distortion=[d1.tolist(),d2.tolist()],
        camera1_to_camera2_rotation=rot.tolist(),camera1_to_camera2_translation_mm=trans.ravel().tolist(),
        baseline_mm=float(np.linalg.norm(trans)),stereo_training_rms_px=rms,
        held_out=dict(file=rows[-1]['label'],corners=len(err),camera2_transfer_rms_px=float(np.sqrt(np.mean(err**2))),
                      camera2_transfer_max_px=float(err.max()),adjacent_edges=len(edge_lengths),
                      triangulated_edge_mean_abs_error_mm=float(np.abs(edge_lengths-square).mean()) if len(edge_lengths) else None))

def solve(paths,square):
    return fit_observations([observe_pair(json.loads(p.read_text()),p.name) for p in paths],square)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--square-mm',type=float,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('pairs',type=Path,nargs='+')
    args=p.parse_args()
    if not np.isfinite(args.square_mm) or args.square_mm<=0:p.error('Square edge must be positive and finite')
    args.output.write_text(json.dumps(solve(args.pairs,args.square_mm),indent=2,allow_nan=False)+'\n')
