"""Exercise the published live-room stereo measurements on frozen RGB arm predictions."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from selenium import webdriver
from selenium.webdriver.chrome.service import Service

here = Path(__file__).resolve().parent
bank = here.parents[1]/'motiongpt/standing-set/clearance-bank'
transfer = bank/'body-transfer'
page = 'https://arpa.net.ai/dancecoach/9/live/'

def read(path):
    return json.loads(path.read_text())

parser = argparse.ArgumentParser()
shoulder_mode=parser.add_mutually_exclusive_group()
shoulder_mode.add_argument('--reference-shoulder',choices=('front','orbit','both'))
shoulder_mode.add_argument('--match-shoulders',action='store_true')
shoulder_mode.add_argument('--reference-joint', choices=('shoulder','elbow','wrist'),
                           help='Diagnostic: supply this joint in both synchronized views.')
parser.add_argument('--correct',choices=('shoulder','both','oblique','oblique-fallback','chain'))
group = parser.add_mutually_exclusive_group()
group.add_argument('--body-fov',action='store_true')
group.add_argument('--reserved-raises',action='store_true')
group.add_argument('--validation', action='store_true')
group.add_argument('--transition-lag', type=int, choices=range(5), metavar='0..4',
                   help='Pair the current front frame with an older oblique frame on held-out transitions.')
args = parser.parse_args()
if args.transition_lag is not None and (args.reference_shoulder or args.match_shoulders):
    parser.error('Transition trials compare RGB estimates and the synchronized reference control.')
if args.reference_joint and args.transition_lag:
    parser.error('Reference-joint substitution requires synchronized cameras.')
model = bank/'wrist-model'
if args.correct:
    sys.path.insert(0,str(model))
    from shoulder import correct_arm
    shoulder_weights = np.load(model/'shoulder.npz')['weights']
    if args.correct in ('oblique','oblique-fallback'):
        from oblique_shoulder import correct_oblique
        oblique_weights=np.load(model/'oblique-shoulder.npz')['weights']
    if args.correct == "chain":
        from arm_chain import correct_chain
        chain_weights = np.load(model/"arm-chain.npz")["weights"]
    wrist_weights = np.load(model/'expanded/weights.npz')['weights'] if args.correct=='both' else None
trials = ([(bank,'clearance-2611252105')] if args.validation else
          [(bank,'clearance-2611252107')] + [(transfer,p.name) for p in sorted(transfer.glob('body-*-arm-*'))])
if args.body_fov:
    zooms = bank/'body-fov'
    trials = [(transfer,f'body-{size}-arm-1.0') for size in (.9,1.1)]
    trials += [(zooms,name) for name in sorted({r['clip'] for r in read(zooms/'images.json').values()})]
if args.reserved_raises:
    reserve = bank/'reserved-raises'
    trials = [(folder,clip) for folder in (reserve,reserve/'original-rig')
              for clip in sorted({r['clip'] for r in read(folder/'images.json').values()})]
if args.transition_lag is not None:
    reserve = bank/'reserved-raises'
    active_side = {f"reserved-{r['seed']}": r['side'] for r in read(reserve/'results.json')}
    trials = [(folder, clip) for folder in (reserve/'timing', reserve/'descent')
              for clip in sorted({r['clip'] for r in read(folder/'images.json').values()})]
options = webdriver.ChromeOptions()
options.add_argument('--headless=new')
options.add_argument('--no-sandbox')
rows = []
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'), options=options) as browser:
    browser.get(page)
    for folder, clip in trials:
        capture = folder/clip/'capture'
        poses = read(folder/'vitpose-predictions.json')['rows']
        index = {(m['view'],m['tick']):key for key,m in read(folder/'images.json').items() if m['clip']==clip}
        if args.correct in ('oblique','oblique-fallback','chain'):
            native={r['case']:r['poses'] for r in read(folder/'vitpose-native.json')['rows']}
        shots = {(s['tick'],s['view']):s for s in read(capture/'scene.json')['shots']}
        with np.load(capture/'mesh.npz') as mesh:
            xyz = mesh['xyz'][:,0]
        inputs = []
        for tick, joints in enumerate(xyz):
            lag = args.transition_lag or 0
            if args.transition_lag is not None and tick < 4:
                continue
            views = [shots[tick,'front'], shots[tick-lag,'orbit']]
            if lag:
                # The synchronized projection control below requires a stationary companion.
                synced = shots[tick,'orbit']
                for key in ('world_to_camera_cv','K'):
                    assert np.array_equal(views[1][key], synced[key])
                assert abs(synced['time_s']-views[1]['time_s']-.02*lag)<1e-6
            transforms = [np.array(s['world_to_camera_cv']) for s in views]
            relative = transforms[1] @ np.linalg.inv(transforms[0])
            cal = dict(k=[s['K'] for s in views],d=[[0]*5]*2,r=relative[:3,:3].tolist(),
                       t=(1000*relative[:3,3]).tolist(),sizes=[[640,480]]*2)
            for i,side in enumerate(('left','right')):
                arm = joints[np.array([16,18,20])+i]
                if args.transition_lag is not None:
                    if side != active_side[clip]:
                        continue
                elif arm[2,2]<=arm[0,2]:
                    continue
                pixels, exact, opposite, side_errors, original_shoulders = [], [], [], [], []
                for view in ('front','orbit'):
                    image_key = index[view,tick-lag if view=='orbit' else tick]
                    people = poses[image_key]
                    p = people[0] if len(people)==1 else {}
                    shoulder=p.get(side+'_shoulder')
                    original_shoulders.append(None if shoulder is None else (np.array(shoulder)/[640,480]).tolist())
                    if args.correct in ('oblique','oblique-fallback'):
                        if view=='orbit':
                            p=correct_oblique(p,native[image_key],side,oblique_weights)
                    elif args.correct == "chain":
                        p = correct_chain(p, native[image_key], side, chain_weights)
                    elif args.correct:
                        p = correct_arm(p,side,shoulder_weights,wrist_weights)
                    pixels.append([(np.array(p[key])/[640,480]).tolist() if key in p else None
                                   for key in (side+'_shoulder',side+'_elbow',side+'_wrist')])
                    other='right' if side=='left' else 'left'
                    opposite.append((np.array(p[other+'_shoulder'])/[640,480]).tolist() if other+'_shoulder' in p else None)
                    shoulder=p.get(side+'_shoulder')
                    target_pair=np.load(capture/(view+'-targets.npy'))[tick,0,[16+i,17-i]]
                    side_errors.append(np.linalg.norm(target_pair-shoulder,axis=1).tolist() if shoulder is not None else None)
                    values = np.load(capture/(view+'-targets.npy'))[tick,0,np.array([16,18,20])+i]
                    exact.append((values/[640,480]).tolist())
                inputs.append(dict(cal=cal, pixels=pixels, exact=exact, side=side, tick=tick,
                                   opposite=opposite,side_errors=side_errors,original_shoulders=original_shoulders,
                                   depth_cm=float((transforms[0] @ np.r_[arm[2],1])[2]*100),
                                   reach_percent=float(100*np.linalg.norm(arm[2]-arm[0])/np.linalg.norm(np.diff(arm,axis=0),axis=1).sum())))
        result = browser.execute_async_script("""
          const [samples,matchShoulders,referenceShoulder,referenceJoint,fallback,done]=arguments;
          import('./stereo-arm.js').then(({reconstructPoint,stereoArmReach})=>{
            done(samples.map(({cal,side,pixels,exact,opposite,original_shoulders})=>{
              let assignment='original';
              if(fallback && reconstructPoint(cal,original_shoulders)){
                pixels[1][0]=original_shoulders[1];
              }
              if(matchShoulders){
                const test=(first,second)=>!!reconstructPoint(cal,[first,second]);
                const direct=test(pixels[0][0],pixels[1][0]) && test(opposite[0],opposite[1]);
                const crossed=test(pixels[0][0],opposite[1]) && test(opposite[0],pixels[1][0]);
                // Keep existing measurements. Only substitute for a rejected pair.
                if(!test(pixels[0][0],pixels[1][0]) && crossed && !direct){
                  pixels[1][0]=opposite[1];
                  assignment='swapped companion';
                }
              }
              if(referenceShoulder){
                for(const [i,view] of ['front','orbit'].entries()){
                  if(referenceShoulder===view || referenceShoulder==='both')pixels[i][0]=exact[i][0];
                }
                assignment='reference shoulder '+referenceShoulder;
              }
              if(referenceJoint){
                const j=['shoulder','elbow','wrist'].indexOf(referenceJoint);
                for(const view of [0,1])pixels[view][j]=exact[view][j];
                assignment='reference '+referenceJoint+' both views';
              }
              return [pixels,exact].map(pair=>{
              const names=['shoulder','elbow','wrist'].map(j=>side+'_'+j);
              const lookup=name=>pair.map(view=>view[names.indexOf(name)]);
              const wrist=reconstructPoint(cal,lookup(names[2]));
              const reach=stereoArmReach(cal,side,lookup);
              const reconstructed=names.filter(n=>reconstructPoint(cal,lookup(n))!==null);
              return {assignment,reconstructed,depth_cm:wrist?wrist.xyz[2]/10:null,reach_percent:reach===null?null:reach*100};
            });}));
          }).catch(e=>done({error:String(e)}));
        """,inputs,args.match_shoulders,args.reference_shoulder,args.reference_joint,args.correct=='oblique-fallback')
        for sample,(pred,control) in zip(inputs,result,strict=True):
            expected = {key:sample[key] for key in ('depth_cm','reach_percent')}
            for key,value in expected.items():
                assert abs(value-control[key])<1e-5
            rows.append(dict(layout=folder.name,clip=clip,tick=sample['tick'],side=sample['side'],rgb=pred,reference=expected,
                             **(dict(shoulder_pixel_errors_own_opposite=sample['side_errors']) if args.match_shoulders else {})))
summary = dict(reconstructed_joints={j:sum(r['side']+'_'+j in r['rgb']['reconstructed'] for r in rows)
                                     for j in ('shoulder','elbow','wrist')})
for key in ('depth_cm','reach_percent'):
    errors = [abs(r['rgb'][key]-r['reference'][key]) for r in rows if r['rgb'][key] is not None]
    summary[key] = dict(total=len(rows),returned=len(errors),median_absolute_error=float(np.median(errors)) if errors else None,
                        maximum_absolute_error=max(errors,default=None),over_ten=sum(x>10 for x in errors))
suffix = ('-body-fov' if args.body_fov else '-reserved' if args.reserved_raises else '-validation' if args.validation else '') + ('-'+args.correct if args.correct else '')
if args.transition_lag is not None:
    suffix += f'-transition-lag-{args.transition_lag}'
if args.reference_shoulder:suffix+='-reference-shoulder-'+args.reference_shoulder
if args.reference_joint:suffix+='-reference-'+args.reference_joint
if args.match_shoulders:suffix+='-shoulder-pairs'
(here/'stereo-wrist'/('rgb-reach-size-check'+suffix+'.json')).write_text(json.dumps(dict(page=page,summary=summary,rows=rows),indent=2)+'\n')
print(summary)
