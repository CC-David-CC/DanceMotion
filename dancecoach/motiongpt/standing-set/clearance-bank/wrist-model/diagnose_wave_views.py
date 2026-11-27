"""Compare reference substitutions and frozen RGB heatmap fallback on the same paired ticks."""
import hashlib
import json
import numpy as np
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from paired_arm import bank, here, read
from wave_views import cal, folder, measure, poses, views

trial = bank.parents[1]/read(folder/'stereo-verification.json')['trial']
labels = read(trial/'blender-views/calibration-and-joints.json')['views']
with np.load(trial/'motion.npz') as z:
    world = z['positions_y_up'][:,[17,19,21]][:,:,[0,2,1]].copy()
world[:,:,1] *= -1
directory = folder.parent/'arm-heatmap-transfer'
heat = {}
for v in views:
    with np.load(directory/f'pred-wave-{v}.npz') as z:
        assert z['input_sha256']==hashlib.sha256((directory/f'rgb-wave-{v}.npz').read_bytes()).hexdigest()
        a,b = [z[k][:,[1,3,5]] for k in ('mixed','waves')]
        heat[v] = ((a+b)/640,np.linalg.norm(a-b,axis=2)<=4)

samples = []
for tick in range(4,len(world)):
    raw, exact, other = [], [], []
    for v in views:
        people = poses[v,tick]
        raw.append([(np.asarray(people[0]['points'][j])/320).tolist()
                    if len(people)==1 and people[0]['scores'][j]>=.2 else None for j in (6,8,10)])
        exact.append((np.array(labels[v]['pixels'])[tick,[17,19,21]]/320).tolist())
        uv,agree = heat[v]
        other.append([uv[tick,j].tolist() if agree[tick,j] else None for j in range(3)])
    left_wrist = []
    for v in views:
        people = poses[v,tick]
        left_wrist.append((np.asarray(people[0]['points'][9])/320).tolist()
                          if len(people)==1 and people[0]['scores'][9]>=.2 else None)
    samples.append(dict(raw=raw,exact=exact,other=other,left_wrist=left_wrist))
options = webdriver.ChromeOptions()
options.add_argument('--headless=new')
options.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'), options=options) as browser:
    browser.get('https://arpa.net.ai/dancecoach/9/live/')
    results = browser.execute_async_script("""
      const [cal,samples,done]=arguments;
      import('./stereo-arm.js').then(({measureStereoArm,reconstructPoint})=>{
        const names=['right_shoulder','right_elbow','right_wrist'];
        const measure=p=>{
          const {wrist,ratio,missing}=measureStereoArm(cal,'right',name=>p.map(v=>v[names.indexOf(name)]));
          return {value:ratio===null?null:[wrist.xyz[2]/10,ratio*100],missing};
        };
        done(samples.map(({raw,exact,other,left_wrist})=>{
          const outcomes={raw:measure(raw),control:measure(exact)};
          const fallback=raw.map(v=>v.slice());
          for(const [j,name] of names.entries()){
            if(!reconstructPoint(cal,raw.map(v=>v[j])) && other.every(v=>v[j])){
              for(const i of [0,1])fallback[i][j]=other[i][j];
            }
            for(const [i,v] of ['front','oblique'].entries()){
              const p=raw.map(a=>a.slice());
              p[i][j]=exact[i][j];outcomes[v+'_'+name]=measure(p);
            }
          }
          const swapped=raw.map(v=>v.slice());
          if(!reconstructPoint(cal,raw.map(v=>v[2])) &&
             !reconstructPoint(cal,left_wrist) &&
             reconstructPoint(cal,[raw[0][2],left_wrist[1]]) &&
             reconstructPoint(cal,[left_wrist[0],raw[1][2]])){
            swapped[1][2]=left_wrist[1];
          }
          outcomes.crossed_wrists=measure(swapped);
          outcomes.heatmap=measure(fallback);
          return outcomes;
        }));
      }).catch(e=>done(String(e)));
    """,cal,samples)
assert len(results)==len(samples)
summary = {}
for key in results[0]:
    returned = accurate = extra = extra_good = 0
    for tick,out in enumerate(results,4):
        value=out[key]['value']
        if value is None:
            assert key!='control'
            continue
        error=abs(np.asarray(value)-measure(world[tick]))
        if key=='control':
            assert max(error)<.001
        good=bool((error<=10).all())
        returned+=1
        accurate+=good
        if out['raw']['value'] is None:
            extra+=1
            extra_good+=good
    summary[key]=dict(returned=returned,both_within_ten=accurate,extra=extra,extra_within_ten=extra_good)
failures={}
for row in results:
    for reason in row['raw']['missing']:
        failures[reason]=failures.get(reason,0)+1
# Check whether a failed wrist corresponds more closely to the opposite wrist label.
wrist_errors = {}
for v in views:
    distances = []
    projected = np.asarray(labels[v]['pixels'])
    for tick,row in enumerate(results,4):
        if 'wrist failed the stereo geometry check' in row['raw']['missing']:
            point = np.asarray(poses[v,tick][0]['points'][10])
            distances.append(np.linalg.norm(projected[tick,[21,20]]-point,axis=1))
    intended, opposite = np.asarray(distances).T
    wrist_errors[v] = dict(frames=len(distances),median_error_px=float(np.median(intended)),
                          nearer_opposite=int((opposite<intended).sum()))
assert summary['raw']['returned']==129
(here/'wave-view-diagnostic.json').write_text(json.dumps(dict(first_tick=4,summary=summary,failures=failures,wrist_errors=wrist_errors,rows=results))+'\n')
print(wrist_errors,summary["crossed_wrists"])
