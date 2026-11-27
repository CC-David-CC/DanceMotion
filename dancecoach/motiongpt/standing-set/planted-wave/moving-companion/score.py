"""Compare current, delayed and stale calibration for synchronized and delayed companion RGB."""
import json
from pathlib import Path
import sys
import numpy as np
from selenium import webdriver
from selenium.webdriver.chrome.service import Service

out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parents[1]/'clearance-bank/wrist-model'))
from paired_arm import bank,read
import wave_views as wave

full_frame='--full-frame' in sys.argv
mesh='--mesh' in sys.argv
detected='--detected' in sys.argv or full_frame or mesh
marked='--markers' in sys.argv or detected
data=out/'markers' if marked else out
evidence=data/'full-frame' if full_frame else data/'detected' if detected else data
if mesh:
    evidence=data/'mesh'
rig=read(data/'camera.json')
assert np.allclose(rig['projection'],wave.cameras['oblique']['projection'])
native=read(evidence/'predictions.json')
assert native['model_hashes']==read(wave.folder/'vitpose-native.json')['model_hashes']
if detected:
    poses={r['tick']:r['poses'] for r in native['rows'] if r['view']=='moving'}
    front={r['tick']:r['poses'] for r in native['rows'] if r['view']=='front'}
    assert sorted(front)==rig['ticks']
else:
    poses={r['tick']:r['poses'] for r in native['rows']}
    front={t:wave.poses['front',t] for t in rig['ticks']}
assert list(poses)==rig['ticks']==list(range(457))
calibrations=[]
extrinsics=[]
for shot in rig['shots']:
    e=np.diag([1,-1,-1,1]) @ shot['world_to_camera']
    rel=e @ np.linalg.inv(wave.extrinsics[0])
    extrinsics.append(e)
    calibrations.append({**wave.cal,'r':rel[:3,:3].tolist(),'t':(1000*rel[:3,3]).tolist()})

def pixels(detections):
    return [(np.asarray(detections[0]['points'][j])/320).tolist() if len(detections)==1 and detections[0]['scores'][j]>=.2 else None for j in (6,8,10)]

def run(browser,rows):
    result=browser.execute_async_script("""
      const [samples,done]=arguments;
      import('./stereo-arm.js').then(({measureStereoArm})=>done(samples.map(([cal,pair])=>{
        const arm=measureStereoArm(cal,'right',n=>pair.map(v=>v[['right_shoulder','right_elbow','right_wrist'].indexOf(n)]));
        return [arm.wrist?arm.wrist.xyz[2]/10:null, arm.ratio===null?null:arm.ratio*100];
      }))).catch(e=>done(String(e)));
    """,rows)
    assert isinstance(result,list) and len(result)==len(rows)
    return result

ticks=range(4,457)
options=webdriver.ChromeOptions()
options.add_argument('--headless=new')
options.add_argument('--no-sandbox')
frozen={}
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as browser:
    browser.get('https://arpa.net.ai/dancecoach/9/live/')
    for name,lag,pose_time in [('synchronized',0,'image'),('starting_pose',0,'start'),
                               ('pose_delayed_80ms',0,'old'),('rgb_delayed_80ms',4,'image')]:
        inputs=[]
        for t in ticks:
            p=t-lag
            idx={'image':p,'start':0,'old':t-4}[pose_time]
            inputs.append([calibrations[idx],[pixels(front[t]),pixels(poses[p])]])
        frozen[name]=run(browser,inputs)
    if marked:
        recovered=read((evidence if mesh else data)/'recovered.json')
        usable=[t for t in ticks if recovered[t]['world_to_camera_cv'] is not None]
        batch=[]
        for t in usable:
            rel=np.array(recovered[t]['world_to_camera_cv'])@np.linalg.inv(wave.extrinsics[0])
            cal={**wave.cal,'r':rel[:3,:3].tolist(),'t':(1000*rel[:3,3]).tolist()}
            batch.append([cal,[pixels(front[t]),pixels(poses[t])]])
        predicted=dict(zip(usable,run(browser,batch),strict=True)) if batch else {}
        frozen['recovered']=[predicted.get(t,[None,None]) for t in ticks]
    (evidence/'frozen.json').write_text(json.dumps(dict(first_tick=4,measurements=frozen))+'\n')
    trial=bank.parents[1]/read(wave.folder/'stereo-verification.json')['trial']
    with np.load(trial/'motion.npz') as z:
        world=z['positions_y_up'][:,[17,19,21]][:,:,[0,2,1]].copy()
    world[:,:,1]*=-1
    controls=[]
    for t in ticks:
        pair=[]
        for k,e in zip(wave.ks,(wave.extrinsics[0],extrinsics[t])):
            uv=world[t]@(np.array(k)@e[:3,:3]).T+np.array(k)@e[:3,3]
            pair.append((uv[:,:2]/uv[:,2:]/320).tolist())
        controls.append([calibrations[t],pair])
    control=run(browser,controls)
reference=np.array([wave.measure(world[t]) for t in ticks])
errors_control=np.max(abs(np.array(control)-reference),axis=0)
assert np.all(errors_control<.001),errors_control
scores={}
for name,rows in frozen.items():
    error=abs(np.array(rows,dtype=float)-reference)
    scores[name]=dict(total=len(rows),depths=int(np.isfinite(error[:,0]).sum()),within_10cm=int((error[:,0]<=10).sum()),
                      arms=int(np.isfinite(error[:,1]).sum()),both_within_ten=int((error<=10).all(axis=1).sum()))
(evidence/'results.json').write_text(json.dumps(scores,indent=2)+'\n')
print(scores)
