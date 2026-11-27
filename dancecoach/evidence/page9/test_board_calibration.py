"""Render known board poses, send them as two web cameras, solve using downloaded pairs."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs,urlsplit

import cv2
import numpy as np
import requests
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]/'observer/calibration'))
from stereo_board import solve

wrist_test='--wrist' in sys.argv
out=here/('stereo-wrist' if wrist_test else 'board-calibration')
sources=['a'*32,'b'*32] if '--source-check' in sys.argv else None
if sources:out=out/'source-check'
out.mkdir(exist_ok=True)
square=25.
K=np.array([[525.,0,240],[0,520,180],[0,0,1]])
baseline=80.
target=cv2.imread(str(here.parents[1]/'site/9/live/calibration-board.png'),0)
corners=np.float32([[0,0,0],[175,0,0],[175,125,0],[0,125,0]])
texture=np.float32([[60,60],[1460,60],[1460,1060],[60,1060]])
rng=np.random.default_rng(30701)
options=webdriver.ChromeOptions()
options.add_argument('--headless=new')
options.add_argument('--no-sandbox')
paths=[]
with TemporaryDirectory(dir=Path.home()) as tmp, webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as b:
    b.execute_cdp_cmd('Browser.setDownloadBehavior',{'behavior':'allow','downloadPath':tmp})
    b.get('https://arpa.net.ai/dancecoach/9/live/')
    b.find_element('id','create').click()
    wait=WebDriverWait(b,15,poll_frequency=.05)
    links=wait.until(lambda d:d.find_elements('css selector','#views a'))
    params=[parse_qs(urlsplit(a.get_attribute('href')).fragment) for a in links]
    endpoint='https://arpa.net.ai/dancecoach/private/rooms/'+params[0]['room'][0]
    try:
        for i in range(1,16):
            rot=rng.uniform([-.50,-.45,-.2],[.50,.45,.2])
            t=rng.uniform([-95,-100,370],[-10,-10,510])
            stamp=requests.get(endpoint+'/1/clock',headers={'Authorization':'Bearer '+params[0]['key'][0]}).json()['room_ms']-10
            for j in range(2):
                pixels=cv2.projectPoints(corners,rot,t-[j*baseline,0,0],K,None)[0].reshape(4,2)
                matrix=cv2.getPerspectiveTransform(texture,pixels)
                frame=cv2.warpPerspective(target,matrix,(480,360),borderValue=170)
                buf=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,85])[1].tobytes()
                requests.put(endpoint+'/'+str(j+1),data=buf,headers={'Authorization':'Bearer '+params[j]['key'][0],
                    **({'X-Camera-Source':sources[j]} if sources else {}),'Content-Type':'image/jpeg','X-Draw-Room-Ms':str(stamp+j*5),'X-Clock-Error-Ms':'2'},timeout=10).raise_for_status()
            wait.until(lambda d:all(label.text.startswith(f'Frame {i} ·') for label in d.find_elements('css selector','#views > section > p:first-of-type')))
            b.find_element('id','pair').click()
            wait.until(lambda d:d.execute_script("const labels=[...document.querySelectorAll('#paired figcaption')];return labels.length===2 && labels.every(l=>l.textContent.includes(arguments[0]))",f'frame {i} ·'))
            b.find_element('css selector','#paired button').click()
            downloaded=Path(tmp)/f'pair-{i}-{i}.json'
            wait.until(lambda _:downloaded.exists())
            path=out/f'pair-{i:02}.json'
            path.write_bytes(downloaded.read_bytes())
            paths.append(path)
        if wrist_test:
            fit=solve(paths,square)
            fit_path=Path(tmp)/'fit.json'
            fit_path.write_text(json.dumps(fit))
            b.find_element('id','stereo-fit').send_keys(str(fit_path))
            b.find_element('id','pose').click()
            photo=cv2.imread(str(here.parents[1]/'observer/live-pose/pose.jpg'))
            tile=cv2.resize(photo,(360,240))
            stamp=requests.get(endpoint+'/1/clock',headers={'Authorization':'Bearer '+params[0]['key'][0]}).json()['room_ms']-10
            for j in range(2):
                frame=np.zeros((360,480,3),np.uint8)
                x=80-42*j
                frame[60:300,x:x+360]=tile
                jpeg=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,85])[1].tobytes()
                (out/f'camera-{j+1}.jpg').write_bytes(jpeg)
                requests.put(endpoint+'/'+str(j+1),data=jpeg,headers={'Authorization':'Bearer '+params[j]['key'][0],
                    **({'X-Camera-Source':sources[j]} if sources else {}),'Content-Type':'image/jpeg','X-Draw-Room-Ms':str(stamp+j*5),'X-Clock-Error-Ms':'2'},timeout=10).raise_for_status()
            wait.until(lambda d:d.execute_script("return [...document.querySelectorAll('#views > section > p:first-of-type')].every(l=>l.textContent.startsWith('Frame 16 ·'))"))
            b.find_element('id','pair').click()
            solve_button=wait.until(lambda d:d.find_element('xpath','//button[contains(text(),"estimate wrist depth")]'))
            solve_button.click()
            reading=wait.until(lambda d:(s if 'optical-axis depth' in (s:=d.find_element('id','paired').text) else None))
            import re
            depths=[float(v) for v in re.findall(r'wrist depth ([0-9.]+) cm',reading)]
            print(reading)
            assert len(depths)==2
            if '--chat' in sys.argv:
                form=b.find_element('css selector','#paired form')
                history=[]
                for question,expected in [('How extended was the left arm as a percentage?', '93.7'),
                                          ('And the right one?', '96.6'),
                                          ('How many centimeters was that wrist above the floor?', None)]:
                    field=form.find_element('tag name','input')
                    field.send_keys(question)
                    form.find_element('tag name','button').click()
                    turn=WebDriverWait(b,60).until(lambda d:next((p for p in d.find_elements(
                        'css selector','#paired section > p') if p.text.startswith(question+' — ')),None))
                    answer=turn.text
                    if expected:
                        assert expected in answer,answer
                        citations=turn.find_elements('tag name','button')
                        assert len(citations)==2
                        for camera,button in enumerate(citations,1):
                            button.click()
                            caption=b.execute_script("return document.activeElement.querySelector('figcaption')?.textContent")
                            assert caption.startswith(f'Camera {camera} · frame 16 ·'),caption
                    else:
                        assert any(term in answer.lower() for term in ['unknown','unavailable','cannot','not ','no ']),answer
                    history.append(dict(question=question,display=answer))
                (out/'depth-chat-browser.json').write_text(json.dumps(history,indent=2)+'\n')
            geometry=b.execute_async_script("""
              const done=arguments[0];
              import('./stereo-arm.js').then(({reconstructPoint:f})=>{
                const k=[[525,0,240],[0,520,180],[0,0,1]],d=[0,0,0,0,0];
                const c={k:[k,k],d:[d,d],r:[[1,0,0],[0,1,0],[0,0,1]],t:[-80,0,0],sizes:[[480,360],[480,360]]};
                const p=(du,dv=0)=>f(c,[[.5,.5],[.5+du/480,.5+dv/360]]);
                done({exact:p(-42),parallel:p(0),behind:p(42),inconsistent:p(-42,30),missing:f(c,[[.5,.5],null])});
              });
            """)
            assert abs(geometry['exact']['xyz'][2]-1000)<1e-6
            assert all(geometry[k] is None for k in ('parallel','behind','inconsistent','missing'))
            if '--moving' in sys.argv:
                from moving_wrist_trial import run
                run(b,wait,endpoint,params,tile,out)
                solve_button=b.find_element('xpath','//button[contains(text(),"estimate wrist depth")]')
            if sources:
                assert fit['camera_sources']==sources
                changed={**fit,'camera_sources':[sources[0],'c'*32]}
                fit_path.write_text(json.dumps(changed))
                b.find_element('id','stereo-fit').send_keys(str(fit_path))
                solve_button.click()
                wait.until(lambda d:'sources differ from this calibration' in d.find_element('id','paired').text)
                mismatch=json.loads(paths[-1].read_text())
                mismatch['cameras'][1]['camera_source']='c'*32
                changed_pair=Path(tmp)/'changed-pair.json'
                changed_pair.write_text(json.dumps(mismatch))
                try: solve([*paths[:-1],changed_pair],square)
                except ValueError as error: assert 'source changed' in str(error)
                else: raise AssertionError('Mixed-source calibration accepted')
                brackets=b.execute_async_script('''
                  const done=arguments[0];
                  import('./stereo-arm.js').then(({bracketSamples})=>{
                    const sample=(ms,seq,source)=>({ms,seq,source,size:[480,360],error:1,pose:{detected_up_to_two:1}});
                    const ok=(x,y)=>!!bracketSamples(sample(50,1,'a'),[sample(0,2,x),sample(100,3,y)]);
                    done([ok('b','b'),ok('b','c'),ok(null,'b'),ok(null,null)]);
                  });
                ''')
                assert brackets==[True,False,False,True]
                (out/'camera-source-checks.json').write_text(json.dumps(dict(
                    calibrated_sources_matched=True,swapped_source_rejected=True,
                    mixed_calibration_batch_rejected=True,brackets_same_changed_partial_legacy=brackets),indent=2)+'\n')
            wrong=Path(tmp)/'wrong.json'
            wrong.write_text(json.dumps({**fit,'room':'different'}))
            b.find_element('id','stereo-fit').send_keys(str(wrong))
            solve_button.click()
            wait.until(lambda d:'same camera resolutions' in d.find_element('id','paired').text)
            (out/'wrist-browser.json').write_text(json.dumps(dict(
                fixture='Public pose photograph on a simulated frontoparallel plane, 42 pixel disparity, fx=525 px, baseline 80 mm.',
                source='dancecoach/observer/live-pose/sources.json',true_depth_cm=100,depths_cm=depths,
                absolute_errors_cm=[abs(v-100) for v in depths],reading=reading,geometry_checks=geometry,wrong_room_rejected=True),indent=2)+'\n')
    finally:b.find_element('id','close').click()
result=solve(paths,square)
result.update(fixture='Rendered flat board, pinhole cameras, no distortion; two browser room inputs and downloaded image pairs.',
              true_baseline_mm=baseline,baseline_error_mm=abs(result['baseline_mm']-baseline))
(out/'evaluation.json').write_text(json.dumps(result,indent=2)+'\n')
print(result['baseline_error_mm'],result['held_out'])
assert result['baseline_error_mm']<3 and result['held_out']['camera2_transfer_rms_px']<2
