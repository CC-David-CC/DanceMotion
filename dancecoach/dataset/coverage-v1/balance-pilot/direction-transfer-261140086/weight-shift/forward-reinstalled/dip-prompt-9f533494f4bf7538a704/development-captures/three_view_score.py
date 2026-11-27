"""Compare calibrated least-squares fusion on identical frames and on all available pairs."""
from pathlib import Path
import json
import numpy as np
from stereo_lag import camera_rays

root=Path(__file__).resolve().parent
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--large',action='store_true')
parser.add_argument('--rig', choices=('small','baseline','large'))
args = parser.parse_args()
rig = args.rig or ('large' if args.large else 'small')
large = rig != 'small'
output = root/(rig+'-rgb') if large else root
records={}
for file in (('predictions.json',) if large else ('mediapipe-ankles.json','side-ankles.json')):
    for row in json.loads((output/file).read_text())['records']:
        records[row['frame'],row['stream']]=row['ankles'][0]
with np.load(root/'261140086-0'/('mri-'+rig)/'training.npz') as pack:
    room=pack['rooms'].tolist().index('studio')
    ids=[pack['cameras'].tolist().index(c) for c in ('Fixed','LowDolly','Side')]
    cv=pack['cv'][room][:,ids]
    K=pack['K'][room][:,ids]
    truth=pack['xyz'][:,pack['joint_names'].tolist().index('left_ankle')]
    other=pack['xyz'][:,pack['joint_names'].tolist().index('right_ankle')]
identity=[]
errors={'original_pair':{},'all_available':{}}
heights = {}
reprojection = {}
for tick in range(0,501,10):
    points=[records[tick,stream] for stream in 'ABC']
    for mode,limit in [('original_pair',2),('all_available',3)]:
        selected=[i for i in range(limit) if points[i] is not None]
        if len(selected)<2:
            continue
        origins,rays=camera_rays(np.array([points[i] for i in selected]),cv[tick,selected],K[tick,selected])
        planes=np.eye(3)-rays[:,:,None]*rays[:,None,:]
        pos=np.linalg.solve(planes.sum(0),(planes@origins[:,:,None]).sum(0)[:,0])
        heights.setdefault(mode, []).append((tick,float(pos[2]),float(truth[tick,2])))
        if mode == 'all_available' and len(selected)==3:
            identity.append(dict(tick=tick, left_mm=float(1000*np.linalg.norm(pos-truth[tick])),
                                 right_mm=float(1000*np.linalg.norm(pos-other[tick])),
                                 separation_mm=float(1000*np.linalg.norm(truth[tick]-other[tick])),
                                 bias_world_mm=((pos-truth[tick])*1000).tolist()))
            camera_xyz = cv[tick,selected,:,:3] @ pos + cv[tick,selected,:,3]
            projected = (K[tick,selected] @ camera_xyz[...,None])[...,0]
            difference = projected[:,:2]/projected[:,2:] - np.asarray(points)
            reprojection[tick] = float(np.linalg.norm(difference,axis=1).max())
        errors[mode][tick]=float(1000*np.linalg.norm(pos-truth[tick]))
common=[t for t in errors['original_pair'] if records[t,'C'] is not None]
summary={}
for mode,values in errors.items():
    summary[mode]=dict(returned=len(values),total=51,median_mm=float(np.median(list(values.values()))),
                       all_three_frames=len(common),matched_median_mm=float(np.median([values[t] for t in common])))
if not large:
    assert abs(summary['original_pair']['median_mm']-json.loads((root/'mediapipe-stereo-score.json').read_text())['median_mm'])<.001
(output/'three-view-score.json').write_text(json.dumps(summary,indent=2)+'\n')

checks = []
for limit in (1, 2, 4, 8):
    accepted = [t for t,residual in reprojection.items() if residual <= limit]
    deviations = [errors['all_available'][t] for t in accepted]
    checks.append(dict(max_reprojection_px=limit, available=len(reprojection), accepted=len(accepted),
                       median_error_mm=float(np.median(deviations)) if deviations else None,
                       worst_error_mm=max(deviations, default=None),
                       within_10mm=sum(e<10 for e in deviations)))
(output/'three-view-consistency.json').write_text(json.dumps(checks,indent=2)+'\n')

(output/'ankle-identity.json').write_text(json.dumps(identity,indent=2)+'\n')

rise = {}
for mode, samples in heights.items():
    series = np.array(samples)
    standing = series[:,0] <= 10
    hold = (series[:,0]>=160) & (series[:,0]<=325)
    if not standing.any() or not hold.any():
        rise[mode] = dict(standing_samples=int(standing.sum()),hold_samples=int(hold.sum()),available=False)
        continue
    relative = 1000*(series[:,1:]-np.median(series[standing,1:],axis=0))
    measured, reference = np.median(relative[hold],axis=0)
    rise[mode] = dict(standing_ticks=series[standing,0].tolist(),hold_samples=int(hold.sum()),
                      measured_hold_rise_mm=float(measured),reference_hold_rise_mm=float(reference),
                      hold_median_absolute_error_mm=float(np.median(np.abs(relative[hold,0]-relative[hold,1]))))
(output/'ankle-rise-score.json').write_text(json.dumps(rise,indent=2)+'\n')

# Apply the same sustained-rise definition to the estimated timeline and to the reference.
def intervals(samples, baseline):
    active = [int(tick) for tick, value in samples if value-baseline >= .035]
    spans = []
    for tick in active:
        if spans and tick == spans[-1][1]+10:
            spans[-1][1] = tick
        else:
            spans.append([tick,tick])
    return [[a/50,b/50] for a,b in spans if b-a>=20]

ticks = np.arange(0,len(truth),10)
observed = [(tick,height) for tick,height,_ in heights['all_available']]
standing = [v for t,v in observed if t<=10]
assert standing
detected = intervals(observed,np.median(standing))
reference = intervals(zip(ticks,truth[ticks,2]),np.median(truth[ticks[:2],2]))
event = dict(sample_hz=5,rise_threshold_mm=35,minimum_duration_s=.4,observed_s=detected,reference_s=reference)
(output/'ankle-rise-intervals.json').write_text(json.dumps(event,indent=2)+'\n')

# Require a sustained return near the standing height before declaring a new repetition.
def return_evidence(observed, spans, baseline):
    records = []
    for first, following in zip(spans, spans[1:]):
        gap = [(t,1000*(v-baseline)) for t,v in observed if first[1]<t/50<following[0]]
        near = {t for t,h in gap if abs(h)<=15}
        confirmed = any({t,t+10,t+20} <= near for t in near)
        records.append(dict(between_s=[first[1],following[0]],samples=len(gap),
                            minimum_observed_rise_mm=min((h for _,h in gap), default=None),
                            near_standing_samples=len(near),return_confirmed=confirmed))
    return records

gaps = return_evidence(observed,detected,np.median(standing))
(output/'ankle-return-evidence.json').write_text(json.dumps(dict(detected_s=detected,gaps=gaps,
    standing_tolerance_mm=15,required_duration_s=.4),indent=2)+'\n')
