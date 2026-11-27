"""Compare frozen image-only estimates with reserved geometry and synchronized time."""
import json
from pathlib import Path
import subprocess
import argparse

import numpy as np
from PIL import Image,ImageDraw

here=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--local',action='store_true')
parser.add_argument('--larger',action='store_true')
parser.add_argument('--stereo-peaks',action='store_true')
parser.add_argument('--elbow',action='store_true')
parser.add_argument('--bank-one',action='store_true')
parser.add_argument('--chain',action='store_true')
parser.add_argument('--right-control',action='store_true')
args=parser.parse_args()
local=args.local or args.stereo_peaks or args.elbow or args.chain
prediction_dir=here/'larger' if args.larger else here
if args.right_control:
    prediction_dir=here/'right-control'
if args.bank_one:
    prediction_dir=here/'bank-one'
if args.chain:
    subprocess.run(['sha256sum','--check','chain-frozen.sha256'],cwd=prediction_dir,check=True)
if args.elbow:
    subprocess.run(['sha256sum','--check','elbow-frozen.sha256'],cwd=prediction_dir,check=True)
if local:
    subprocess.run(['sha256sum','--check','local-frozen.sha256'],cwd=prediction_dir,check=True)
if not (args.elbow or args.chain):
    subprocess.run(['sha256sum','--check','frozen.sha256'],cwd=prediction_dir,check=True)
root=here.parents[2]
site=root/'site/6'
build='1.1' if args.larger else '0.9'
trial=next((root/f'motiongpt/standing-set/overhead-transfer/head-relative-{build}').glob('standing-controller-*'))
if args.bank_one:
    trial,=(root/'motiongpt/standing-set/overhead-transfer/archive').glob('a346d6*/0.9/adjusted/standing-controller-*')
if args.right_control:
    trial,=(root/'motiongpt/standing-set/overhead-transfer/archive').glob('0798fc*/1.1/adjusted/standing-controller-*')
views=trial/'blender-views'
cameras=json.loads((views/'calibration-and-joints.json').read_text())['views']
with np.load(trial/'motion.npz') as motion:
    times=motion['time_s']
    pose=motion['positions_y_up']
    world=pose[:,20,1]-pose[:,15,1]
    arm_length=np.linalg.norm(pose[:,20]-pose[:,18],axis=1)+np.linalg.norm(pose[:,18]-pose[:,16],axis=1)
names=('front','low-side')
stats={}
tracks={}
modes=('added-low','local-patches') if local else ('baseline','added-low')
if args.stereo_peaks:
    stereo_dir=here/f'stereo-{build}'
    subprocess.run(['sha256sum','--check','frozen.sha256'],cwd=stereo_dir,check=True)
    stereo=np.load(stereo_dir/'predictions.npy')
    modes=('local-patches','stereo-peaks')

if args.elbow:
    modes=('local-patches','elbow-patches','elbow-rotated')

if args.chain:
    modes=('local-patches','chain-independent','chain-connected')
    chain_predictions={name:np.load(prediction_dir/f'arm-chain-{name}.npy') for name in names}

def predictions(mode,name):
    if mode.startswith('chain-'):
        return chain_predictions[name][:,int(mode=='chain-connected'),:2]
    if mode=='stereo-peaks':
        return stereo[:,names.index(name)]
    return np.load(prediction_dir/f'{mode}-{name}.npy')

for mode in modes:
    equations=[]
    errors={}
    near_elbow=[]
    near_other_wrist=[]
    for name in names:
        cam=cameras[name]
        labels=np.array(cam['pixels'])[:,[15,20]]
        pixels=predictions(mode,name)
        assert pixels.shape==labels.shape
        error=np.linalg.norm(pixels-labels,axis=2)
        nearest=np.linalg.norm(pixels[:,1,None,:]-np.asarray(cam['pixels']),axis=-1).argmin(axis=1)
        near_other_wrist.append(nearest==21)
        near_elbow.append(nearest==18)
        errors[name]=dict(zip(['head','wrist'],error.mean(0)))
        proj=np.array(cam['projection'])@cam['world_to_camera']
        ndc=pixels/np.array(cam['resolution'])*[2,-2]+[-1,1]
        equations.extend(ndc[:,:,i,None]*proj[3]-proj[i] for i in range(2))
    _,_,vh=np.linalg.svd(np.stack(equations,axis=2))
    positions=vh[:,:,-1,:3]/vh[:,:,-1,3:]
    clearance=positions[:,1,2]-positions[:,0,2]
    tracks[mode]=clearance
    positive=world>0
    called=clearance>0
    stats[mode]=dict(per_view_mean_error_px=errors,clearance_mae_cm=100*np.abs(clearance-world).mean(),
        true_positive=int(sum(positive & called)),false_positive=int(sum(~positive & called)),
        both_views_nearest_left_elbow_while_physically_overhead=int((positive & near_elbow[0] & near_elbow[1]).sum()),
        false_negative=int(sum(positive & ~called)),true_negative=int(sum(~positive & ~called)))
    if args.chain:
        stats[mode]['low_side_nearest_opposite_wrist_on_overhead_frames']=int((positive & near_other_wrist[1]).sum())
    if args.elbow or args.chain:
        stats[mode].update(clearance_mae_arm_lengths=np.mean(np.abs(clearance-world)/arm_length),
                           signed_mean_height_bias_cm=100*np.mean(clearance-world))
stem='overhead-local-patches' if local else 'overhead-rgb-observer'
if args.stereo_peaks: stem='overhead-stereo-peaks'
if args.elbow: stem='overhead-elbow-detector'
if args.chain: stem='overhead-arm-path'
if args.larger: stem+='-larger'
if args.bank_one: stem+='-bank-one'
if args.right_control: stem+='-right-control'
filename=stem+'.mp4'
displayed=modes[-1]
cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x376','-r','50','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(site/filename)]
preds=[predictions(displayed,name) for name in names]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as ff:
    for i,t in enumerate(times):
        im=Image.new('RGB',(640,376),'#121a20')
        d=ImageDraw.Draw(im)
        for k,name in enumerate(names):
            with Image.open(views/name/f'frame-{i+1:04}.png') as src:
                im.paste(src.convert('RGB'),(320*k,24))
            d.text((8+k*320,6),name+' | ring: truth  cross: RGB estimate',fill='white')
            if args.chain:
                path=chain_predictions[name][i,1,[3,2,1]]+[320*k,24]
                d.line([tuple(point) for point in path],fill='#a5e580',width=2)
            for truth,est,color in zip(np.array(cameras[name]['pixels'])[i,[15,20]],preds[k][i],('#61d9ec','#ffb34a')):
                x,y=truth+[320*k,24]
                d.ellipse((x-4,y-4,x+4,y+4),outline=color,width=2)
                x,y=est+[320*k,24]
                d.line((x-5,y,x+5,y),fill=color,width=2)
                d.line((x,y-5,x,y+5),fill=color,width=2)
        d.text((8,353),f"{t:.2f} s   MuJoCo {100*world[i]:+.1f} cm   RGB stereo {100*tracks[displayed][i]:+.1f} cm",fill='white')
        ff.stdin.write(im.tobytes())
    ff.stdin.close()
    if ff.wait(): raise RuntimeError('encoder failed')
report=dict(method='Two independent single-view image predictions of head joint and left wrist, followed by calibrated stereo triangulation. The low-side training variant adds 440 low-side training images of the same two archive motions. Both models were frozen on raw RGB before scoring.',frames=len(world),world_positive=int(sum(world>0)),models=stats)
if local:
    report['method']='Same 1,320 training images. Compare a whole-image ridge regressor and a foreground patch regression forest. Both predict head and left wrist per view before calibrated stereo triangulation. This performance has previously been scored.'
if args.stereo_peaks:
    report['method']='Same frozen local forest, comparing independent maxima with eight suppressed peaks per view matched by score and calibrated reprojection error. Current images and supplied camera matrices only. Previously inspected motion and rigs.'
if args.elbow:
    report['method']='Same 1,320 training frames, local forest settings and independent image maxima. Add elbow supervision and near-elbow training samples, then add four in-plane training orientations. Predictions frozen before calibrated stereo scoring.'
if args.chain:
    report['right_wrist_above_head_frames']=int((pose[:,21,1]>pose[:,15,1]).sum())
    report['method']='Same 1,320 RGB training images. Trained head, left wrist, elbow and shoulder heatmaps. Compare four-joint independent maxima with a path score combining joint heatmaps, training color frequencies along each limb, and projected length penalties. Stereo follows independent per-camera inference. Previously inspected performances.'
(site/(stem+'.json')).write_text(json.dumps(report,indent=2)+'\n')
np.savez_compressed(here/(stem+'-heights.npz' if local else 'evaluated-heights.npz'),reference_m=world,**tracks)
p=site/'events.json'
catalog=json.loads(p.read_text())
event=dict(id='overhead-rgb-observer',label='RGB-only overhead wrist estimates',session='Overhead RGB observer training-camera test',subject='Smaller simulated dancer',replay_description='The attached 4.8-second prediction replay shows both cameras with the added-low model predictions drawn as crosses and reference joints as rings. Cite this event to open the replay.',video=filename,start_s=0,end_s=len(world)/50,**report)
if local:
    event.update(id=stem,label='Local patch head and wrist detector',session='Local patch RGB overhead evaluation',
                 replay_description='The attached replay draws local patch estimates as crosses and true projections as rings.')
if args.larger:
    event.update(subject='Larger simulated dancer',session='Larger build local patch RGB test',label='Local patch estimates on larger build')
if args.stereo_peaks:
    event.update(id=stem,label='Calibrated peak pairing on '+build+'x build',
                 session='Calibrated joint candidate matching '+build+'x',
                 replay_description='The attached replay displays calibrated stereo peak estimates as crosses and ground truth as rings.')
if args.elbow:
    test='bank one left raise' if args.bank_one else build+'x build'
    event.update(id=stem,label='Elbow-aware wrist estimates / '+test,session='Elbow supervision and rotation / '+test,
                 replay_description='Play the attached two-camera replay. Crosses show the elbow-supervised, rotation-augmented model estimates. Rings show reference joint projections.')
if args.chain:
    test='bank one left raise' if args.bank_one else build+'x build'
    if args.right_control:
        test='right-hand control'
        event['subject']='Larger simulated dancer performing a right raise'
    event.update(id=stem,label='Connected arm path / '+test,session='Shoulder elbow wrist path / '+test,
                 replay_description='The green line follows the estimated shoulder, elbow and wrist. Crosses are predictions and rings are reference projections. The attached video opens both views.')
if args.right_control and args.chain:
    event['models']={name:{'false_left_overhead_frames':row['false_positive'],'left_clearance_mae_cm':row['clearance_mae_cm']} for name,row in stats.items()}
    event['reference_left_overhead_frames']=int((world>0).sum())
catalog['events']=[e for e in catalog['events'] if e['id']!=event['id']]+[event]
p.write_text(json.dumps(catalog,indent=2)+'\n')
print(report)
