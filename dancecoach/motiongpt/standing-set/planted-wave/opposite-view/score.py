"""Compare only the companion camera on identical wave ticks with the published stereo module."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
from selenium import webdriver
from selenium.webdriver.chrome.service import Service

out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parents[1]/'clearance-bank/wrist-model'))
import wave_views as wave
from paired_arm import read,bank

trial=bank.parents[1]/read(wave.folder/'stereo-verification.json')['trial']
camera=read(out/'camera.json')
estimates=read(out/'predictions.json')
assert estimates['model_hashes']==read(wave.folder/'vitpose-native.json')['model_hashes']
opposite={r['tick']:r['poses'] for r in estimates['rows']}
ticks=camera['ticks']
assert sorted(opposite)==ticks
with np.load(trial/'motion.npz') as z:
    world=z['positions_y_up'][:,[17,19,21]][:,:,[0,2,1]].copy()
world[:,:,1]*=-1
options=webdriver.ChromeOptions()
options.add_argument('--headless=new')
options.add_argument('--no-sandbox')
rows={}
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as browser:
    browser.get('https://arpa.net.ai/dancecoach/9/live/')
    for view in ('oblique','opposite'):
        c=camera if view=='opposite' else wave.cameras[view]
        mat=np.diag([1,-1,-1,1])@c['world_to_camera']
        relative=mat@np.linalg.inv(wave.extrinsics[0])
        assert np.allclose(c['projection'],wave.cameras['oblique']['projection'])
        cal={**wave.cal,'r':relative[:3,:3].tolist(),'t':(1000*relative[:3,3]).tolist()}
        samples=[]
        for t in ticks:
            inputs=[wave.poses['front',t],opposite[t] if view=='opposite' else wave.poses[view,t]]
            pix=[[(np.array(p[0]['points'][j])/320).tolist() if len(p)==1 and p[0]['scores'][j]>=.2 else None
                  for j in (6,8,10)] for p in inputs]
            samples.append(pix)
        output=browser.execute_async_script("""
          const [cal,rows,done]=arguments;
          import('./stereo-arm.js').then(({measureStereoArm})=>done(rows.map(pair=>{
            const arm=measureStereoArm(cal,'right',n=>pair.map(v=>v[['right_shoulder','right_elbow','right_wrist'].indexOf(n)]));
            return {depth:arm.wrist?.xyz[2]/10||null,reach:arm.ratio===null?null:arm.ratio*100};
          }))).catch(e=>done(String(e)));
        """,cal,samples)
        assert len(output)==len(ticks)
        rows[view]=[]
        for t,pair,measurement in zip(ticks,samples,output,strict=True):
            uv=np.array(wave.ks[1])@(mat@np.r_[world[t,-1],1])[:3]
            truth_px=uv[:2]/uv[2]
            pred=pair[1][-1]
            rows[view].append(dict(tick=t,**measurement,reference=wave.measure(world[t]),wrist_px=truth_px.tolist(),
                                   predicted_px=None if pred is None else (320*np.array(pred)).tolist()))
summary={}
for view,data in rows.items():
    depths=[abs(r['depth']-r['reference'][0]) for r in data if r['depth'] is not None]
    arms=[r for r in data if r['reach'] is not None]
    errors=[np.linalg.norm(np.array(r['predicted_px'])-r['wrist_px']) for r in data if r['predicted_px'] is not None]
    summary[view]=dict(ticks=len(data),depths=len(depths),depth_within_10cm=sum(bool(e<=10) for e in depths),
                       reaches=len(arms),both_within_ten=sum(bool(max(abs(r['reach']-r['reference'][1]),abs(r['depth']-r['reference'][0]))<=10) for r in arms),
                       median_wrist_error_px=float(np.median(errors)))
(out/'results.json').write_text(json.dumps(dict(summary=summary,rows=rows),indent=2)+'\n')
print(summary)
with subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x348','-r','5','-i','-',
                       '-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'wrist-comparison.mp4')],stdin=subprocess.PIPE) as encoder:
    for i,t in enumerate(ticks):
        frame=Image.new('RGB',(640,348),'#18252c')
        for offset,view in [(0,'oblique'),(320,'opposite')]:
            path=trial/'blender-views/oblique'/f'rgb-{t+1:04}.png' if not offset else out/'rgb'/f'opposite-{t:04}.png'
            with Image.open(path) as im:
                frame.paste(im.convert('RGB'),(offset,0))
            d=ImageDraw.Draw(frame)
            r=rows[view][i]
            x,y=r['wrist_px'];x+=offset
            d.ellipse((x-6,y-6,x+6,y+6),outline='cyan',width=2)
            if r['predicted_px']:
                x,y=r['predicted_px'];x+=offset
                d.line((x-5,y,x+5,y),fill='yellow',width=2)
                d.line((x,y-5,x,y+5),fill='yellow',width=2)
            d.text((offset+8,5),view.title(),fill='white')
        d.text((8,327),f'{t/50:.2f} s    Cyan ring: simulated right wrist    Yellow cross: camera estimate',fill='white')
        encoder.stdin.write(frame.tobytes())
    encoder.stdin.close()
    assert encoder.wait()==0
