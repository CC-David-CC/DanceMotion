"""Evaluate causal, short-term wrist association in synchronized calibrated camera pairs."""
import json

import cv2
import numpy as np
from selenium import webdriver
from selenium.webdriver.chrome.service import Service

from paired_arm import bank, cameras, here, observations, read
import wave_views as wave

reserve = bank/'reserved-raises'
wave_trial = bank.parents[1]/read(wave.folder/'stereo-verification.json')['trial']


def sequences():
    wave_frames = len(wave.poses)//2
    yield ('wave',1,wave.cal,
           [[wave.poses[v,t] for v in wave.views] for t in range(wave_frames)],
           [wave_trial/'blender-views/oblique'/f'rgb-{t+1:04}.png' for t in range(wave_frames)])
    for window in ('timing','descent'):
        folder = reserve/window
        data = observations(folder)
        for clip in sorted({c for c,_,_ in data}):
            ticks = sorted(t for c,v,t in data if c==clip and v=='front')
            assert ticks==list(range(len(ticks)))
            camera = cameras(folder,clip)
            ks,es = zip(*(camera[v,0] for v in ('front','orbit')))
            for (v,_),(k,e) in camera.items():
                i = int(v=='orbit')
                np.testing.assert_array_equal(k,ks[i])
                np.testing.assert_array_equal(e,es[i])
            rel = es[1]@np.linalg.inv(es[0])
            cal = dict(k=[k.tolist() for k in ks],r=rel[:3,:3].tolist(),t=(1000*rel[:3,3]).tolist(),
                       sizes=[[640,480]]*2,d=[[0]*5]*2)
            yield (window+'/'+clip,int(clip.endswith('3102')),cal,
                   [[data[clip,v,t] for v in ('front','orbit')] for t in ticks],
                   [folder/clip/'capture/orbit'/f'{t:04}.png' for t in ticks])


def wrist_flow(start, end, original, size):
    if original is None:
        return None
    point = np.float32(original).reshape(1,1,2)*size
    opts = dict(winSize=(15,15),maxLevel=2)
    nxt,ok,_ = cv2.calcOpticalFlowPyrLK(start,end,point,None,**opts)
    back,valid,_ = cv2.calcOpticalFlowPyrLK(end,start,nxt,None,**opts)
    if not (ok.item() and valid.item()) or np.linalg.norm(back-point)>1:
        return None
    return (nxt.reshape(2)/size).tolist()


def inputs(poses, paths, cal):
    images, rows = [], []
    size = np.float32(cal['sizes'][1])
    for tick,(pair,path) in enumerate(zip(poses,paths,strict=True)):
        frame = cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
        assert frame.shape==tuple(size[::-1])
        raw = []
        for i,people in enumerate(pair):
            raw.append([(np.asarray(people[0]['points'][j])/cal['sizes'][i]).tolist()
                        if len(people)==1 and people[0]['scores'][j]>=.2 else None for j in range(5,11)])
        flow = [[wrist_flow(previous,frame,rows[tick-age]['raw'][1][4+s],size) for s in (0,1)]
                for age,previous in enumerate(reversed(images),1)]
        rows.append(dict(raw=raw,flow=flow))
        images = (images+[frame])[-4:]
    return rows


observer = """
const [rows,cal,side,done]=arguments;
import('./stereo-arm.js').then(({reconstructPoint,measureStereoArm})=>{
  const last=[-100,-100], size=cal.sizes[1];
  const dist=(a,b)=>a&&b?Math.hypot(...a.map((x,i)=>(x-b[i])*size[i])):Infinity;
  done(rows.map(({raw,flow},t)=>{
    const direct=[0,1].map(s=>reconstructPoint(cal,raw.map(v=>v[4+s])));
    const prev=last.map((time,s)=>flow[t-time-1]?.[s]);
    const other=1-side;
    function measure(point){
      const arm=measureStereoArm(cal,'active',name=>{
        const j=['active_shoulder','active_elbow','active_wrist'].indexOf(name);
        return [raw[0][2*j+side],j===2?point:raw[1][2*j+side]];
      });
      return arm.ratio===null?null:[arm.wrist.xyz[2]/10,100*arm.ratio];
    }
    const baseline=measure(raw[1][4+side]);
    let value=baseline, source='direct';
    let wrist=direct[side], depthSource=wrist?'direct':null;
    function follow(point,kind){
      const candidate=reconstructPoint(cal,[raw[0][4+side],point]);
      if(!wrist && candidate){wrist=candidate; depthSource=kind;}
      return measure(point);
    }
    if(!direct[side] && prev[side]){
      const candidate=raw[1][4+other];
      // A competing wrist must follow this track better than its own identified history.
      if(prev[other] && !direct[other] && dist(candidate,prev[side])<=4 &&
         dist(candidate,prev[other])>dist(candidate,prev[side])+4){
        value=follow(candidate,'reassigned');if(value)source='reassigned';
      }
      if(!value && (!prev[other] || dist(prev[side],prev[other])>4)){
        value=follow(prev[side],'optical flow');if(value)source='optical flow';
      }
    }
    direct.forEach((p,s)=>{if(p)last[s]=t});
    return {tick:t,baseline,value,depth_cm:wrist?wrist.xyz[2]/10:null,depth_source:depthSource,age:value?t-last[side]:null,source:value?source:null};
  }));
}).catch(e=>done(String(e)));
"""

cv2.setNumThreads(1)
options = webdriver.ChromeOptions()
options.add_argument('--headless=new')
options.add_argument('--no-sandbox')
frozen = {}
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as browser:
    browser.get('https://arpa.net.ai/dancecoach/9/live/')
    for name,side,cal,poses,paths in sequences():
        result = browser.execute_async_script(observer,inputs(poses,paths,cal),cal,side)
        assert isinstance(result,list) and len(result)==len(paths)
        frozen[name] = result[4:]
(here/'tracked-wrists-frozen.json').write_text(json.dumps(frozen)+'\n')

summary = {}
for name,rows in frozen.items():
    if name=='wave':
        with np.load(wave_trial/'motion.npz') as motion:
            world = motion['positions_y_up'][:,[17,19,21]][:,:,[0,2,1]].copy()
        world[:,:,1]*=-1
        extrinsic = wave.extrinsics[0]
    else:
        window,clip = name.split('/')
        with np.load(reserve/window/clip/'capture/mesh.npz') as mesh:
            world = mesh['xyz'][:,0,np.array([16,18,20])+int(clip.endswith('3102'))]
        extrinsic = cameras(reserve/window,clip)['front',0][1]
    counts = dict(frames=len(rows),direct=0,direct_accurate=0)
    extra_errors = []
    for r in rows:
        arm=world[r['tick']]
        truth = [100*(extrinsic@np.r_[arm[-1],1])[2],
                 100*np.linalg.norm(arm[-1]-arm[0])/np.linalg.norm(np.diff(arm,axis=0),axis=1).sum()]
        if r['baseline'] is not None:
            assert r['baseline']==r['value'] and r['source']=='direct'
        if r['value'] is not None:
            key=r['source']
            counts[key]=counts.get(key,0)+1
            err=abs(np.asarray(r['value'])-truth)
            if key!='direct':
                extra_errors.append((r['age'],*err))
            good=bool((err<=10).all())
            counts[key+'_accurate']=counts.get(key+'_accurate',0)+int(good)
    for age in range(1,5):
        errors = np.array([e[1:] for e in extra_errors if e[0]==age])
        if len(errors):
            counts[f'age_{age}'] = dict(n=len(errors),within_ten_each=(errors<=10).sum(axis=0).tolist(),
                                        both=int((errors<=10).all(axis=1).sum()))
    summary[name]=counts
(here/'tracked-wrists-scores.json').write_text(json.dumps(summary,indent=2)+'\n')
print(summary)
