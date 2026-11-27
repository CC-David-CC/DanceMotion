"""Compare nearest-frame and interpolated wrist depths in the calibrated browser room."""
import sys
from selenium.webdriver.support.ui import WebDriverWait
import json
import re
import cv2
import numpy as np
import requests

def run(browser,wait,endpoint,params,tile,out):
    rows=[]
    seq=[16,16]
    headers=[{'Authorization':'Bearer '+p['key'][0]} for p in params]
    def send(j,x,ms,file):
        frame=np.zeros((360,480,3),np.uint8)
        frame[60:300,x:x+360]=tile
        raw=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,85])[1].tobytes()
        (out/file).write_bytes(raw)
        requests.put(endpoint+'/'+str(j+1),headers={**headers[j],'Content-Type':'image/jpeg',
            'X-Draw-Room-Ms':str(ms),'X-Clock-Error-Ms':'2'},data=raw,timeout=10).raise_for_status()
        seq[j]+=1
        wait.until(lambda d:d.execute_script("return document.querySelectorAll('#views > section > p:first-of-type')[arguments[0]].textContent.startsWith(arguments[1])",
                                            j,f'Frame {seq[j]} ·'))
    for reversal in (False,True):
        cases=[(s,l) for s in (-.2,.2) for l in ((60,) if reversal else (20,40,60,80))]
        for speed,lag in cases:
            stamp=requests.get(endpoint+'/1/clock',headers=headers[0]).json()['room_ms']-300
            prefix=f'{"reversal" if reversal else "motion"}-{speed}-{lag}'
            send(1,38-round(lag*speed),stamp-lag,prefix+'-before.jpg')
            send(0,80,stamp,prefix+'-primary.jpg')
            send(1,38+round((200-lag)*(-speed if reversal else speed)),stamp+200-lag,prefix+'-after.jpg')
            browser.find_element('id','pair').click()
            wait.until(lambda d:d.execute_script("return document.querySelector('#paired figcaption')?.textContent.includes(arguments[0])",f'frame {seq[0]} ·'))
            browser.find_element('xpath','//button[contains(text(),"estimate wrist depth")]').click()
            raw=wait.until(lambda d:(m if (m:=re.findall(r'wrist depth ([0-9.]+) cm',d.find_element('id','paired').text)) else None))
            browser.find_element('css selector','#paired summary').click()
            browser.find_element('xpath','//button[contains(text(),"estimate time-aligned depth")]').click()
            answer=wait.until(lambda d:(s if 'Estimated depth at' in (s:=d.find_element('css selector','#paired details p').text) else None))
            adjusted=re.findall(r'wrist ([0-9.]+) cm',answer)
            assert len(adjusted)==len(raw)==2,(raw,answer)
            if not rows and '--chat' in sys.argv:
                form=browser.find_element('css selector','#paired details form')
                field=form.find_element('tag name','input')
                question='What was the estimated depth of the left wrist?'
                field.send_keys(question)
                form.find_element('tag name','button').click()
                turn=WebDriverWait(browser,60).until(lambda d:next((p for p in d.find_elements(
                    'css selector','#paired details section > p') if p.text.startswith(question+' — ')),None))
                assert adjusted[0] in turn.text,turn.text
                cited=[]
                for button in turn.find_elements('tag name','button'):
                    button.click()
                    cited.append(browser.execute_script("return document.activeElement.querySelector('figcaption').textContent"))
                assert len(set(cited))==3
                assert [label.split(' · ')[:2] for label in cited]==[
                    ['Camera 1',f'frame {seq[0]}'],['Camera 2',f'frame {seq[1]-1}'],['Camera 2',f'frame {seq[1]}']]
                (out/'aligned-depth-chat-browser.json').write_text(json.dumps(dict(
                    question=question,display=turn.text,cited_frames=cited),indent=2)+'\n')
            rows.append(dict(reversal=reversal,speed_px_s=speed*1000,lag_ms=lag,nearest_cm=list(map(float,raw)),
                             interpolated_cm=list(map(float,adjusted)),reading=answer))
    report=dict(fixture='Public photograph on a 100 cm plane translating horizontally. Camera 2 samples bracket camera 1 by 200 ms total, declared clock errors 2 ms each.',
                trials=rows,mean_absolute_error_cm={mode:{field:float(np.abs(np.array([r[field] for r in rows if r['reversal']==reverse])-100).mean())
                for field in ('nearest_cm','interpolated_cm')} for mode,reverse in [('linear',False),('reversal',True)]})
    gates=browser.execute_async_script("""
        const done=arguments[0];
        import('./stereo-arm.js').then(({bracketSamples:f})=>{
          const frame=(ms,seq,error=2)=>({ms,seq,error,size:[480,360],pose:{detected_up_to_two:1}});
          const p=frame(100,1);
          done([f(p,[frame(80,1),frame(150,3)]),f(p,[frame(99,1),frame(150,2)]),
                f(p,[frame(10,1),frame(60,2)]),f(p,[frame(20,1),frame(300,2)])]);
        });
    """)
    assert gates==[None]*4,gates
    report['withheld']=['missing intervening sample','clock uncertainty overlaps target','only earlier samples','span over 250 ms']
    (out/'moving-depth-browser.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report['mean_absolute_error_cm'])
