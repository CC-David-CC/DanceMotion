"""Exercise a reviewer measurement on the deployed room with pose detection disabled."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs,urlsplit
import re
import numpy as np
import requests
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

parser=argparse.ArgumentParser()
parser.add_argument("--aid",action="store_true")
parser.add_argument('--image-only',action='store_true')
args=parser.parse_args()
aid=args.aid or args.image_only
here=Path(__file__).resolve().parent
root=here.parents[2]
take='right912small'
dataset=root/'evidence/page10/gap-wrist/angle/orbit/room-observer'
source=json.loads((dataset/'sparse/right912small-at_loss.json').read_text())['observations'][0]
rig=json.loads((root/'site/10/wrist-track'/take/'rig.json').read_text())
o=webdriver.ChromeOptions();o.add_argument('--headless=new');o.add_argument('--no-sandbox')
with TemporaryDirectory(dir=Path.home()) as tmp,webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=o) as b:
    b.execute_cdp_cmd('Browser.setDownloadBehavior',{'behavior':'allow','downloadPath':tmp})
    b.set_window_size(420,850)
    wait=WebDriverWait(b,45)
    b.get('https://arpa.net.ai/dancecoach/9/live/')
    if aid:b.find_element('id','pose').click()
    b.find_element('id','create').click()
    try:
        links=wait.until(lambda _:b.find_elements('css selector','#views a'))
        params=[parse_qs(urlsplit(a.get_attribute('href')).fragment) for a in links]
        room=params[0]['room'][0]
        endpoint='https://arpa.net.ai/dancecoach/private/rooms/'+room
        source_ids=['a'*32,'b'*32]
        stamp=requests.get(endpoint+'/1/clock',headers={'Authorization':'Bearer '+params[0]['key'][0]},timeout=10).json()['room_ms']-1
        for j,view in enumerate(('front','oblique')):
            body=(dataset/take/'room'/view/'frame-0001.jpg').read_bytes()
            r=requests.put(endpoint+'/'+str(j+1),data=body,headers={'Authorization':'Bearer '+params[j]['key'][0],
                'X-Camera-Source':source_ids[j],'Content-Type':'image/jpeg','X-Draw-Room-Ms':str(stamp),'X-Clock-Error-Ms':'2'},timeout=10);r.raise_for_status()
        wait.until(lambda _:b.find_element('id','pair').is_enabled())
        assert b.find_element('id','pose').is_selected()==aid
        b.find_element('id','pair').click()
        start=wait.until(lambda _:b.find_element('xpath','//button[text()="Mark a wrist in both frames"]'))
        start.click();assert 'Choose the fitted calibration' in b.find_element('id','paired').text
        row=rig['rows'][0]
        fit=dict(room=room,camera_sizes_wh=[[320,320]]*2,camera_sources=source_ids,intrinsics=rig['k'],
                 distortion=[[0]*5]*2,camera1_to_camera2_rotation=row['r'],camera1_to_camera2_translation_mm=row['t'])
        path=Path(tmp)/'fit.json';path.write_text(json.dumps(fit))
        b.find_element('id','stereo-fit').send_keys(str(path));start.click()
        box=wait.until(lambda _:b.find_element('class name','manual-wrist'))
        confirm=box.find_element('tag name','button')
        def tap(points):
            for c,p in zip(box.find_elements('tag name','canvas'),points):
                b.execute_script('const [c,p]=arguments,r=c.getBoundingClientRect();c.dispatchEvent(new MouseEvent("click",{clientX:r.left+p[0]*r.width/320,clientY:r.top+p[1]*r.height/320}));',c,p)
        tap([(15,15),(300,300)]);confirm.click()
        assert 'Adjust the selections' in box.text and not box.find_elements('tag name','form')
        toggle=box.find_element('css selector','input[type="checkbox"]')
        if aid:
            assert toggle.is_enabled()
            toggle.click()
            assert 'suggestions in camera 1.' in b.find_element('id','paired').text
            side=box.find_element('tag name','select')
            from selenium.webdriver.support.ui import Select
            Select(side).select_by_value('left')
            assert not confirm.is_enabled()
            Select(side).select_by_value('right')
            if not toggle.is_selected():toggle.click()
        else:assert not toggle.is_enabled()
        tap(source['points']);confirm.click()
        status=box.find_element('tag name','p').text
        depth=float(re.search(r'depth ([\d.]+) cm',status)[1])
        target=source['xyz_front_camera_mm'][2]/10
        assert abs(depth-target)<5,(depth,target)
        b.find_element('id','pair').click()
        assert b.find_element('id','manual-history').is_displayed()
        form=box.find_element('tag name','form');turns=[]
        for question in ['Who identified this wrist and what was its depth?', 'How far above the floor was it?']:
            form.find_element('tag name','input').send_keys(question);form.find_element('tag name','button').click()
            reply=wait.until(lambda _:next((p for p in box.find_elements('css selector','section > p') if p.text.startswith(question+' — ')),None))
            answer=reply.text;print(answer,flush=True)
            if not turns:
                assert str(depth).removesuffix('.0') in answer and any(term in answer.lower() for term in ('reviewer','manual','user','visitor'))
                citations=reply.find_elements('tag name','button');assert len(citations)==2
                for i,c in enumerate(citations,1):
                    c.click();assert b.execute_script("return document.activeElement.querySelector('figcaption')?.textContent").startswith(f'Camera {i} · frame 1')
            else:assert any(term in answer.lower() for term in ('unknown','unavailable','cannot','no ','not '))
            turns.append(answer)
        if aid:
            question='Which camera showed a model suggestion while I tapped, which model was it, and who selected the final wrist?'
            form.find_element('tag name','input').send_keys(question);form.find_element('tag name','button').click()
            reply=wait.until(lambda _:next((p.text for p in box.find_elements('css selector','section > p') if p.text.startswith(question+' — ')),None))
            body=reply.split(' — ',1)[1].split('Camera 1 · frame')[0].lower()
            assert 'mediapipe' in body and 'reviewer' in body and ('camera 1' in body or 'first camera' in body),reply
            turns.append(reply)
            repeat=box.find_element('xpath','.//button[text()="Repeat wrist taps on clean frames"]')
            repeat.click()
            b.find_element('xpath','//dialog//button[text()="Cancel repeat"]').click()
            repeat.click()
            modal=b.find_element('css selector','dialog[open]')
            compare=modal.find_element('xpath','.//button[text()="Compare selections"]')
            assert not compare.is_enabled()
            Select(modal.find_element('tag name','select')).select_by_value('second')
            cvs=modal.find_elements('tag name','canvas')
            raw=b.find_elements('css selector','#paired > figure canvas')
            assert len(raw)==len(cvs)==2
            for c,original in zip(cvs,raw):
                assert b.execute_script("""const data=c=>c.getContext('2d').getImageData(0,0,c.width,c.height).data;
                    const [a,d]=Array.from(arguments,data);return a.length===d.length && a.every((v,i)=>v===d[i]);""",c,original)
            for c,xy in zip(cvs,[(15,15),(300,300)] if args.image_only else source['points']):
                b.execute_script('const [c,x,y]=arguments,r=c.getBoundingClientRect();c.dispatchEvent(new MouseEvent("click",{clientX:r.left+x*r.width/320,clientY:r.top+y*r.height/320}));',c,xy[0]+2,xy[1])
            compare.click()
            if args.image_only:
                assert 'camera rays disagree' in modal.text
                modal.find_element('xpath','.//button[text()="Keep image measurements"]').click()
                assert 'image measurements retained' in box.text
                box.find_element('css selector','.repeat-comparison summary').click()
            else:
                wait.until(lambda _:'reconstructed positions differ by' in box.text)
                question='How far apart were the two reviewers’ 3D selections in cm? Was this dancer movement?'
                form.find_element('tag name','input').send_keys(question);form.find_element('tag name','button').click()
                reply=wait.until(lambda _:next((p.text for p in box.find_elements('css selector','section > p') if p.text.startswith(question+' — ')),None))
                turns.append(reply)
                box.find_element('xpath','.//button[text()="Inspect original and repeat taps"]').click()
                assert box.find_element('class name','repeat-comparison').get_property('open')
            b.find_element('id','download-timing').click()
            log=Path(tmp)/'dancecoach-room-timing.json'
            wait.until(lambda _:log.exists())
            exported=json.loads(log.read_text())['manual_wrists'][0]
            if args.image_only:
                second=exported['image_repeat']
                assert second['reviewer']=='second' and 'repeat' not in exported
                assert 'xyz_camera1_mm' not in second and 'separation_cm' not in second
            else:
                second=exported['repeat']
                assert second['reviewer']=='second' and 0<second['separation_cm']<10
                assert np.allclose(second['offsets_px'],[2,2],atol=1.1) and abs(np.linalg.norm(np.array(second['xyz_camera1_mm'])-exported['xyz_camera1_mm'])/10-second['separation_cm'])<1e-6
                print(reply,second['separation_cm'],flush=True)
                answer=reply.split(' — ')[1].split('Camera 1 ·')[0]
                numbers=re.findall(r'([0-9]+(?:\.[0-9]+)?)\s*(?:cm|centimeters?)',answer,re.I)
                assert any(abs(float(n)-second['separation_cm'])<.11 for n in numbers) and any(w in answer.lower() for w in ('not','no ','same','disagreement','identical')),answer
            model=second['model_comparisons']
            assert model[1] is None and model[0]['model_sha256']
            offset=np.linalg.norm((np.asarray(model[0]['point'])-second['points'][0])*model[0]['image_size'])
            assert abs(model[0]['offset_px']-offset)<1e-6
            assert 'camera 2 unavailable' in box.text and 'model purple cross' in box.text
            prompt='How far in pixels was the model wrist from the repeat reviewer in each camera?'
            form.find_element('tag name','input').send_keys(prompt);form.find_element('tag name','button').click()
            response=wait.until(lambda _:next((p for p in box.find_elements('css selector','section > p') if p.text.startswith(prompt+' — ')),None))
            wording=b.execute_script('return arguments[0].firstChild.textContent',response)
            assert any(abs(float(n)-offset)<.51 for n in re.findall(r'\d+(?:\.\d+)?',wording)) and 'camera 2' in wording.lower(),wording
            assert any(term in wording.lower() for term in ('unavailable','no ','not ','unknown','missing')),wording
            response.find_element('xpath','.//button[text()="Inspect original and repeat taps"]').click()
            assert box.find_element('class name','repeat-comparison').get_property('open')
            turns.append(wording)
            if args.image_only:
                follow='Did those repeat taps give a second 3D wrist position?'
                form.find_element('tag name','input').send_keys(follow);form.find_element('tag name','button').click()
                row=wait.until(lambda _:next((p for p in box.find_elements('css selector','section > p') if p.text.startswith(follow+' — ')),None))
                result=b.execute_script('return arguments[0].firstChild.textContent',row)
                assert any(x in result.split(' — ')[1].lower() for x in ('no','unavailable','failed','couldn’t','could not')),result
                turns.append(result)
            hints=exported['suggestions_at_tap']
            assert hints[1] is None and hints[0]['model_sha256'] and np.linalg.norm(np.array(hints[0]['point'])-exported['points'][0])*320>30
            b.switch_to.new_window('tab')
            try:
                b.get('https://arpa.net.ai/dancecoach/10/review/')
                b.find_element('id','timing').send_keys(str(log))
                expected='Repeat image measurements · camera rays disagreed' if args.image_only else 'Repeat on identical frames · second reviewer'
                wait.until(lambda _:expected in b.find_element('id','results').text)
                wait.until(lambda _:f'camera 1 {offset:.1f} px, camera 2 unavailable' in b.find_element('id','results').text)
                wait.until(lambda _:'Camera 1 showed a mediapipe' in b.find_element('id','results').text)
            finally:
                b.close();b.switch_to.window(b.window_handles[0])
        camera=json.loads((dataset.parent/take/'cameras.json').read_text())
        wrist=np.load(root/camera['trial']/'motion.npz')['positions_y_up'][0,21,[0,2,1]]*[1,-1,1]
        true_depth=-100*(np.asarray(camera['views']['front']['world_to_camera'])@np.r_[wrist,1])[2]
        assert abs(true_depth-depth)<10
        report=dict(clip=take,source_tick=0,images='unmarked JPEGs',clicks='scripted proxy reviewer using cuff-derived positions',
                    native_wrist_depth_cm=true_depth,retained_after_pair_refresh=True,pose_detection=aid,frozen_camera_calibration='known simulation matrices for source tick zero',missing_fit_checked=True,
                    inconsistent_rays_rejected=True,depth_cm=depth,prior_browser_depth_cm=target,measurement=status,turns=turns)
        if aid:report['exported_selection']=exported
        (here/('image-only.json' if args.image_only else 'assisted.json' if aid else 'browser.json')).write_text(json.dumps(report,indent=2)+'\n')
    finally:
        b.execute_script("document.querySelector('dialog[open]')?.close()")
        b.find_element('id','close').click()
        wait.until(lambda _:not b.find_elements('css selector','#manual-measurements details'))
