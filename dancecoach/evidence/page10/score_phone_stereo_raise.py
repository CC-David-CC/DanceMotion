"""Recover wrist relative to shoulder from frozen JPEG poses and supplied camera calibration."""
from pathlib import Path
from itertools import product
import argparse
import json
import cv2
import numpy as np

here = Path(__file__).resolve().parent
out = here/'phone-camera-rotation/vitpose'
bank = here.parents[1]/'motiongpt/standing-set/clearance-bank/reserved-raises'
read = lambda p: json.loads(p.read_text())
parser = argparse.ArgumentParser()
group = parser.add_mutually_exclusive_group()
group.add_argument('--body-transfer', dest='transfer', action='store_const', const='body-transfer')
group.add_argument('--open-arms', dest='transfer', action='store_const', const='open-arms-transfer')
group.add_argument('--open-arms-5hz', dest='transfer', action='store_const', const='open-arms-5hz')
transfer = parser.parse_args().transfer
layouts = [('original',bank/'original-rig'),('rotated',bank)]
if transfer:
    out = out.parent/transfer/'vitpose'
    layouts = [(transfer,bank.parent/transfer)]
poses = {(r['case'],r['view']):r['poses'][0] for r in read(out/'frozen.json')['rows']}
# Pixel centers under the 640x480 to 480x360 sender resize.
resize = np.array([[.75,0,-.125],[0,.75,-.125],[0,0,1]])

def arm_pixels(key, mode, side):
    pose = poses[key,mode]
    indices = np.array([5,7,9]) + (1-side if mode=='reflected' else side)
    arm = np.array(pose['points'])[indices]
    if mode=='reflected':
        arm[:,0] = 479-arm[:,0]
    if min(np.array(pose['scores'])[indices])>=.2 and np.all((arm>=0)&(arm<[480,360])):
        return arm

def reconstruct(cameras, pixels):
    h = cv2.triangulatePoints(*cameras, *[p.T.copy() for p in pixels])
    if min(abs(h[3]))<1e-9:
        return None
    h /= h[3].copy()
    residual = np.zeros(len(h.T))
    for cam, points in zip(cameras,pixels,strict=True):
        q = (cam@h).T
        if min(q[:,2])<=0:
            return None
        residual = np.maximum(residual,np.linalg.norm(q[:,:2]/q[:,2:]-points,axis=1))
    arm = h[:3].T
    height = arm[2,2]-arm[0,2]
    return dict(arm_xyz=arm.tolist(),height_m=float(height),residual_px=float(residual.max()),joint_residual_px=residual.tolist())

weights = np.load(bank.parent/"vitpose-fusion.npz")["weights"]
rows = []
for layout,folder in layouts:
    manifest = read(folder/'images.json')
    keys = {(m['clip'],m['tick'],m['view']):k for k,m in manifest.items()}
    for clip in sorted({m['clip'] for m in manifest.values()}):
        shots = read(folder/clip/'capture/scene.json')['shots']
        for tick in sorted({s['tick'] for s in shots}):
            pair = [next(s for s in shots if s['tick']==tick and s['view']==v) for v in ('front','orbit')]
            assert pair[0]['source_tick']==pair[1]['source_tick']
            cameras = [resize @ s['K'] @ np.array(s['world_to_camera_cv'])[:3] for s in pair]
            for side in (0,1):
                row = dict(layout=layout,clip=clip,tick=tick,side=side,source_tick=pair[0]['source_tick'])
                features = [1.]
                for s in pair:
                    arm = arm_pixels(keys[clip,tick,s['view']],'direct',side)
                    if arm is not None:
                        length = np.linalg.norm(np.diff(arm,axis=0),axis=1).sum()
                        features.extend((arm[0,1]-arm[1:,1])/length)
                row['learned_height_arm_lengths'] = float(weights@features) if len(features)==5 else None
                candidates = []
                for modes in product(('direct','reflected'),repeat=2):
                    pixels = [arm_pixels(keys[clip,tick,s['view']],m,side) for s,m in zip(pair,modes,strict=True)]
                    if any(p is None for p in pixels):continue
                    estimate = reconstruct(cameras,pixels)
                    if estimate:
                        estimate.update(modes=modes)
                        candidates.append(estimate)
                direct = next((c for c in candidates if c['modes']==('direct','direct')),None)
                best = min(candidates,key=lambda c:c['residual_px'],default=None)
                row.update(direct=direct,screened=best if best and best['residual_px']<=5 else None)
                end = min(candidates,key=lambda c:max(c['joint_residual_px'][::2]),default=None)
                row['endpoints'] = end if end and max(end['joint_residual_px'][::2])<=5 else None
                rows.append(row)
frozen = out/'stereo-frozen.json'
frozen.write_text(json.dumps(rows)+'\n')
rows = read(frozen)
for row in rows:
    truth_folder = bank.parent/transfer if transfer else bank
    xyz = np.load(truth_folder/row['clip']/'capture/mesh.npz')['xyz'][row['tick'],0]
    shoulder,wrist = xyz[[16+row['side'],20+row['side']]]
    row['actual_m'] = float(wrist[2]-shoulder[2])
    for method in ('direct','screened','endpoints'):
        c = row[method]
        if c:
            est = np.asarray(c['arm_xyz'])[2]
            errors = np.linalg.norm(xyz[[20+row['side'],21-row['side']]]-est,axis=1)
            c.update(wrist_error_m=float(errors[0]),nearer_correct=bool(errors[0]<errors[1]))
summary = {}
for method in ('direct','screened','endpoints'):
    reports = [r for r in rows if r[method]]
    above = [r for r in rows if r['actual_m']>0]
    summary[method] = dict(total=len(rows),reported=len(reports),above=len(above),
        correctly_raised=sum(bool(r[method] and r[method]['height_m']>0 and r[method]['nearer_correct']) for r in above),
        false_raised=sum(r['actual_m']<=0 and r[method]['height_m']>0 for r in reports),
        median_wrist_error_cm=100*float(np.median([r[method]['wrist_error_m'] for r in reports])))
# Require the existing learned predictor and the screened geometric reconstruction
# to agree on the sign before returning the geometric height.
for row in rows:
    c = row['screened']
    learned = row['learned_height_arm_lengths']
    row['agrees'] = c is not None and learned is not None and (learned>0)==(c['height_m']>0)
supported = [r for r in rows if r['agrees']]
summary['agreement'] = dict(total=len(rows), reported=len(supported),
    correctly_raised=sum(r['actual_m']>0 and r['screened']['height_m']>0 and r['screened']['nearer_correct'] for r in supported),
    false_raised=sum(r['actual_m']<=0 and r['screened']['height_m']>0 for r in supported),
    false_below=sum(r['actual_m']>0 and r['screened']['height_m']<=0 for r in supported))
candidate = [r for r in rows if r['endpoints'] and r['learned_height_arm_lengths'] is not None
             and (r['endpoints']['height_m']>0)==(r['learned_height_arm_lengths']>0)]
summary['endpoint_agreement'] = dict(reported=len(candidate),
    correctly_raised=sum(r['actual_m']>0 and r['endpoints']['height_m']>0 and r['endpoints']['nearer_correct'] for r in candidate),
    false_raised=sum(r['actual_m']<=0 and r['endpoints']['height_m']>0 for r in candidate),
    false_below=sum(r['actual_m']>0 and r['endpoints']['height_m']<=0 for r in candidate))
(out/'stereo-scores.json').write_text(json.dumps(dict(summary=summary,rows=rows),indent=2)+'\n')
print(summary)
if not transfer:
    example = next(r for r in rows if r['clip'].endswith('3101') and r['tick']==6 and r['layout']=='original' and r['side']==0)
    print(example)
