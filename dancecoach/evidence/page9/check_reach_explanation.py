"""Exercise complete and inconsistent arm geometry in the deployed laptop replay."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit

import requests
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

out = Path(__file__).resolve().parent/'stereo-wrist'
base = 'https://arpa.net.ai/dancecoach'
options = webdriver.ChromeOptions()
options.add_argument('--headless=new')
options.add_argument('--no-sandbox')
with TemporaryDirectory(dir=Path.home()) as tmp, webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as b:
    b.get(base+'/9/live/')
    b.find_element('id','create').click()
    wait = WebDriverWait(b,25,poll_frequency=.1)
    links = wait.until(lambda d:d.find_elements('css selector','#views a'))
    cameras = [parse_qs(urlsplit(a.get_attribute('href')).fragment) for a in links]
    try:
        room = cameras[0]['room'][0]
        endpoint = base+'/private/rooms/'+room
        b.find_element('id','pose').click()
        stamp = requests.get(endpoint+'/1/clock',headers={'Authorization':'Bearer '+cameras[0]['key'][0]},timeout=10).json()['room_ms']
        for i,sender in enumerate(cameras,1):
            response = requests.put(endpoint+'/'+str(i),data=(out/f'camera-{i}.jpg').read_bytes(),
                    headers={'Authorization':'Bearer '+sender['key'][0], 'Content-Type':'image/jpeg',
                             'X-Draw-Room-Ms':str(stamp),'X-Clock-Error-Ms':'2'},timeout=10)
            response.raise_for_status()
        wait.until(lambda d: all(p.text.startswith('Frame 1 ·') for p in d.find_elements('css selector','#views > section > p:first-of-type')))
        b.find_element('id','pair').click()
        solve = wait.until(lambda d:d.find_element('xpath','//button[contains(text(),"estimate wrist depth")]'))
        fit = json.loads((out/'evaluation.json').read_text())
        fit['room']=room
        readings = {}
        for condition,offset in [('matched',0),('vertical_mismatch',80)]:
            fit['intrinsics'][1][1][2]+=offset
            path = Path(tmp)/(condition+'.json')
            path.write_text(json.dumps(fit))
            b.find_element('id','stereo-fit').send_keys(str(path))
            solve.click()
            reading = wait.until(lambda d:(s if 'Estimated shoulder-to-wrist' in (s:=solve.find_element('xpath','following-sibling::p').text) else None))
            readings[condition]=reading
        assert 'left 93.' in readings['matched'] and 'right 96.' in readings['matched'], readings
        assert all(j+' failed the stereo geometry check' in readings['vertical_mismatch'] for j in ('shoulder','elbow','wrist')),readings
        missing = b.execute_async_script('''
          const done=arguments[0];
          import('./stereo-arm.js').then(({measureStereoArm})=>{
            const k=[[500,0,240],[0,500,180],[0,0,1]],d=[0,0,0,0,0];
            const cal={k:[k,k],d:[d,d],r:[[1,0,0],[0,1,0],[0,0,1]],t:[-80,0,0],sizes:[[480,360],[480,360]]};
            done(measureStereoArm(cal,'left',name=>[[.6,.5],name==='left_shoulder'?null:[.5,.5]]).missing);
          }).catch(e=>done(String(e)));
        ''')
        assert missing==['shoulder unavailable in camera 2']
        readings['missing_camera_input']=missing
        overlays=b.execute_script("""
          const select=[...document.querySelectorAll('#paired select')].find(s=>[...s.options].some(o=>o.value==='left_wrist'));
          const figures=[...document.querySelectorAll('#paired > figure')];
          function choose(key){select.value=key;select.dispatchEvent(new Event('change'));}
          function capture(){return figures.map(f=>{
            const c=f.querySelector('canvas');
            return c.getContext('2d').getImageData(0,0,c.width,c.height);
          });}
          choose('original');const originals=capture();
          const results={};
          for(const key of ['left_shoulder','right_wrist','original']){
            choose(key);
            results[key]=capture().map(({data,width},j)=>{
              let xmin=width,ymin=Infinity,xmax=-1,ymax=-1,count=0;
              const prior=originals[j].data;
              for(let k=0;k<data.length;k+=4){
                if(data[k]===prior[k] && data[k+1]===prior[k+1] && data[k+2]===prior[k+2])continue;
                const x=k/4%width,y=Math.floor(k/4/width);
                xmin=Math.min(xmin,x);xmax=Math.max(xmax,x);ymin=Math.min(ymin,y);ymax=Math.max(ymax,y);count++;
              }
              return {pixels:count,bounds:count?[xmin,ymin,xmax,ymax]:null,note:figures[j].querySelector('span').textContent};
            });
          }
          return results;
        """)
        for joint in ('left_shoulder','right_wrist'):
            assert len(overlays[joint])==2
            for item in overlays[joint]:
                x,y,x1,y1=item['bounds']
                assert 50<item['pixels']<625 and 18<x1-x<25 and 18<y1-y<25 and joint.replace('_',' ') in item['note']
        assert all(item['pixels']==0 for item in overlays['original'])
        assert all(a['bounds']!=b['bounds'] for a,b in zip(overlays['left_shoulder'],overlays['right_wrist']))
        readings['landmark_inspection']=overlays
        form=b.find_element('css selector','#paired form')
        question='Why was the left reach unavailable? Which joints failed in this pair?'
        form.find_element('tag name','input').send_keys(question)
        form.find_element('tag name','button').click()
        turn=WebDriverWait(b,60).until(lambda d:next((p for p in d.find_elements('css selector','#paired section > p')
                                                     if p.text.startswith(question+' — ')),None))
        answer=b.execute_script("return arguments[0].firstChild.textContent",turn).split(' — ',1)[1]
        assert all(j in answer.lower() for j in ('shoulder','elbow','wrist')), answer
        citations=[]
        for button in turn.find_elements('tag name','button'):
            button.click()
            citations.append(b.execute_script("return document.activeElement.querySelector('figcaption').textContent"))
        assert [label.split(' · ')[:2] for label in citations]==[['Camera 1','frame 1'],['Camera 2','frame 1']],citations
        readings['discussion']=dict(question=question,answer=answer,citations=citations)
        selector=b.find_element('xpath',"//select[option[@value='left_shoulder']]")
        def inspect(key):
            b.execute_script("arguments[0].value=arguments[1];arguments[0].dispatchEvent(new Event('change'))",selector,key)
        linked=[]
        for joint, other, prompt in [('left_shoulder','right_wrist','Which joint am I inspecting and did it reconstruct?'),
                                     ('right_wrist','left_shoulder','And what about this joint now?')]:
            inspect(joint)
            form.find_element('tag name','input').send_keys(prompt)
            form.find_element('tag name','button').click()
            inspect(other)
            row=WebDriverWait(b,60).until(lambda d:next((p for p in d.find_elements('css selector','#paired section > p')
                                                        if p.text.startswith(prompt+' — ')),None))
            model_answer=b.execute_script("return arguments[0].firstChild.textContent",row).split(' — ',1)[1]
            assert joint.replace('_',' ') in model_answer.lower(),model_answer
            buttons=row.find_elements('tag name','button')
            assert len(buttons)==2,row.text
            for button in buttons:
                inspect(other)
                button.click()
                assert selector.get_attribute('value')==joint
                assert b.execute_script("return document.activeElement.querySelector('figcaption').textContent")==button.text
            linked.append(dict(question=prompt,joint=joint,answer=model_answer,citations=[b.text for b in buttons]))
        readings['landmark_discussion']=linked
        (out/'reach-explanation-browser.json').write_text(json.dumps(readings,indent=2)+'\n')
        print(readings)
    finally:
        b.find_element('id','close').click()
