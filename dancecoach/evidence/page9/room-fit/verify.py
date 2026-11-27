"""Calibrate the deployed viewer from board images, then measure with the fitted cameras."""
import base64
import cv2
import numpy as np
import json
from tempfile import TemporaryDirectory
import re
import argparse
from pathlib import Path
from urllib.parse import parse_qs,urlsplit
import requests
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

parser=argparse.ArgumentParser()
parser.add_argument("--close-target",action="store_true")
parser.add_argument("--reviewer-repeat",action="store_true")
args=parser.parse_args()
close=args.close_target
repeat_test=args.reviewer_repeat
target="6" if repeat_test else "3.2" if close else "5"
here=Path(__file__).resolve().parent
o=webdriver.ChromeOptions();o.add_argument('--headless=new');o.add_argument('--no-sandbox')
with TemporaryDirectory(dir=Path.home()) as tmp, webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=o) as b, requests.Session() as http:
    b.execute_cdp_cmd('Browser.setDownloadBehavior',{'behavior':'allow','downloadPath':tmp})
    b.set_window_size(420,850)
    wait=WebDriverWait(b,20,poll_frequency=.08)
    b.get('https://arpa.net.ai/dancecoach/9/live/')
    b.find_element('id','create').click()
    try:
        links=wait.until(lambda _:b.find_elements('css selector','#views a'))
        keys=[parse_qs(urlsplit(a.get_attribute('href')).fragment) for a in links]
        url='https://arpa.net.ai/dancecoach/private/rooms/'+keys[0]['room'][0]
        def auth(i):return {'Authorization':'Bearer '+keys[i]['key'][0]}
        def send(images,n):
            stamp=http.get(url+'/1/clock',headers=auth(0),timeout=10).json()['room_ms']-1
            for i,img in enumerate(images):
                r=http.put(f'{url}/{i+1}',data=img,headers={**auth(i),'Content-Type':'image/jpeg',
                   'X-Draw-Room-Ms':str(stamp),'X-Clock-Error-Ms':'2','X-Camera-Source':'ab'[i]*32},timeout=10);r.raise_for_status()
            wait.until(lambda _:all(l.text.startswith(f'Frame {n} ·') for l in b.find_elements('css selector','#views > section > p:first-of-type')))
            b.find_element('id','pair').click()
            wait.until(lambda _:b.execute_script("return [...document.querySelectorAll('#paired > figure figcaption')].filter(c=>c.textContent.includes(arguments[0])).length===2",f'frame {n} ·'))
        def button(label):return b.find_element('xpath','//button[text()="'+label+'"]')
        detail=b.find_element('xpath','//summary[text()="Calibrate two stationary cameras"]');detail.click()
        b.find_element('id','square-mm').send_keys('25')
        sets=sorted((here.parent/'board-calibration').glob('pair-*.json'))
        assert len(sets)==15
        for n,p in enumerate(sets,1):
            cams=json.loads(p.read_text())['cameras']
            send([base64.b64decode(c['jpeg'].split(',')[1]) for c in cams],n)
            button('Add board pose').click()
            wait.until(lambda _:f'Added pose {n} with' in b.find_element('id','board-status').text)
            if n==8:assert not b.find_element('id','fit-board').is_enabled()
        b.find_element('id','fit-board').click()
        status=wait.until(lambda _: (s if 'Fit active' in (s:=b.find_element('id','board-status').text) else False))
        b.find_element('id','download-fit').click()
        fit_path=Path(tmp)/'room-calibration.json';wait.until(lambda _:fit_path.exists())
        saved=json.loads(fit_path.read_text())
        assert len(saved['training_pairs'])==14 and saved['held_out']['file']=='pair-15-15'
        print(status,flush=True)
        baseline=float(re.search(r'baseline ([\d.]+)',status)[1]);assert abs(baseline-80)<3
        rms=float(re.search(r'RMS ([\d.]+)',status)[1]);assert rms<2
        edges=float(re.search(r'edge error ([\d.]+)',status)[1]);assert edges<2
        # Known stationary board, then translate camera 2 along the baseline only.
        def rendered_board(baseline_mm,floor=False):
            target=cv2.imread(str(here.parents[2]/'site/9/live/calibration-board.png'),0)
            plane=np.float32([[0,0,0],[175,0,0],[175,125,0],[0,125,0]])
            tile=np.float32([[60,60],[1460,60],[1460,1060],[60,1060]])
            k=np.float64([[525,0,240],[0,520,180],[0,0,1]])
            frames=[]
            for i in (0,1):
                rotation=np.array([-0.65,0,0]) if floor else np.array([.16,-.17,.08])
                origin=np.array([-26.,-63.,400.]) if floor else np.array([-26.,-63.,485.])
                xy=cv2.projectPoints(plane,rotation,origin-[i*baseline_mm,0,0],k,None)[0].reshape(4,2)
                h=cv2.getPerspectiveTransform(tile,xy)
                image=cv2.warpPerspective(target,h,(480,360),borderValue=170)
                frames.append(cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,85])[1].tobytes())
            return frames
        checks=[]
        button('Check current camera fit').click()
        wait.until(lambda _:'fresh board pair' in b.find_element('id','board-status').text)
        for n,baseline_mm,expected in [(16,80,'passed'),(17,96,'failed'),(18,80,'passed')]:
            send(rendered_board(baseline_mm,floor=n==18),n)
            button('Board is flat on floor · set floor reference' if n==18 else 'Check current camera fit').click()
            try:
                wait.until(lambda _: 'Board check '+expected in b.find_element('id','paired').text)
            except Exception:
                print(b.find_element('id','paired').text,b.find_element('id','board-status').text,flush=True)
                raise
            checks.append(dict(camera_baseline_mm=baseline_mm,status=b.find_element('id','board-status').text))
            print(checks[-1],flush=True)
            if expected=='failed':
                button('Mark a wrist in both frames').click()
                wait.until(lambda _:'board check failed for this fit' in b.find_element('id','paired').text)
                assert not b.find_elements('class name','manual-wrist')
        image=cv2.imread(str(here.parent/'stereo-wrist/camera-1.jpg'))
        shifted=cv2.warpAffine(image,np.float32([[1,0,-120],[0,1,0]]),(480,360))
        send([cv2.imencode('.jpg',img)[1].tobytes() for img in (image,shifted)],19)
        button('Mark a wrist in both frames').click()
        box=wait.until(lambda _:b.find_element('class name','manual-wrist'))
        for c,x in zip(box.find_elements('tag name','canvas'),[240,120]):
            b.execute_script('const [c,x]=arguments,r=c.getBoundingClientRect();c.dispatchEvent(new MouseEvent("click",{clientX:r.left+x*r.width/480,clientY:r.top+80*r.height/360}));',c,x)
        button('Confirm same dancer and measure').click()
        reading=b.find_element('id','manual-measurements').text
        print(reading,flush=True)
        depth=float(re.search(r'depth ([\d.]+)',reading)[1])
        assert abs(depth-35)<5
        height=float(re.search(r'floor: ([-\d.]+) cm',reading)[1])
        normal=cv2.Rodrigues(np.array([-0.65,0.,0.]))[0][:,2]
        wrist=np.array([0.,(80-180)*350/520,350.])
        physical_height=float(normal@(np.array([-26.,-63.,400.])-wrist)/10)
        print('Known floor height',physical_height,'estimated',height,flush=True)
        assert abs(height-physical_height)<5
        form=box.find_element('tag name','form')
        form.find_element('tag name','input').send_keys('How high above the floor was that wrist in centimeters, and how was the floor identified?')
        form.find_element('tag name','button').click()
        answer=wait.until(lambda _:next((p.text for p in box.find_elements('css selector','section > p') if ' — ' in p.text),None))
        assert str(height).removesuffix('.0') in answer and ('board' in answer or 'reviewer' in answer),answer
        from selenium.webdriver.support.ui import Select
        goal_form=box.find_element('xpath','.//button[text()="Save change before retry"]/parent::form')
        Select(goal_form.find_element('tag name','select')).select_by_value('lower')
        goal_form.find_element('tag name','input').send_keys(target)
        goal_form.find_element('tag name','button').click()
        wait.until(lambda _:f'Requested before retry: lower by at least {target} cm.' in box.text)
        # A second sample shifts the corresponding feature down by 80 pixels in both views.
        moved=[cv2.warpAffine(img,np.float32([[1,0,0],[0,1,80]]),(480,360)) for img in (image,shifted)]
        send([cv2.imencode('.jpg',img)[1].tobytes() for img in moved],20)
        button('Mark a wrist in both frames').click()
        current=wait.until(lambda _:b.find_element('css selector','#paired .manual-wrist'))
        for c,x in zip(current.find_elements('tag name','canvas'),[240,120]):
            b.execute_script('const [c,x]=arguments,r=c.getBoundingClientRect();c.dispatchEvent(new MouseEvent("click",{clientX:r.left+x*r.width/480,clientY:r.top+160*r.height/360}));',c,x)
        current.find_element('xpath','.//button[text()="Confirm same dancer and measure"]').click()
        form=current.find_element('tag name','form')
        Select(form.find_element('tag name','select')).select_by_value('1')
        form.find_element('tag name','input').send_keys('Was the right wrist higher or lower at the second marked instant? By how many centimeters?')
        form.find_element('tag name','button').click()
        comparison=wait.until(lambda _:next((p for p in current.find_elements('css selector','section > p') if ' — ' in p.text),None))
        later=float(re.search(r'floor: ([-\d.]+) cm',current.text)[1])
        delta=round(later-height,1)
        assert abs(delta+normal[1]*80*350/520/10)<1 and delta<0
        assert 'lower' in comparison.text.lower() and str(abs(delta)) in comparison.text,comparison.text
        links=comparison.find_elements('tag name','button');assert len(links)==4
        for link in links:
            link.click()
            assert b.switch_to.active_element.tag_name=='figure' and link.text in b.switch_to.active_element.text
        comparative_answer=comparison.text
        if repeat_test:
            def repeat_pick(container,y):
                container.find_element('xpath','.//button[text()="Repeat wrist taps on clean frames"]').click()
                modal=b.find_element('css selector','dialog[open]')
                Select(modal.find_element('tag name','select')).select_by_value('second')
                for c,x in zip(modal.find_elements('tag name','canvas'),[240,120]):
                    b.execute_script('const [c,x,y]=arguments,r=c.getBoundingClientRect();c.dispatchEvent(new MouseEvent("click",{clientX:r.left+x*r.width/480,clientY:r.top+y*r.height/360}));',c,x,y)
                modal.find_element('xpath','.//button[text()="Compare selections"]').click()
                wait.until(lambda _:'Repeat floor height' in container.text)
            repeat_pick(box,60)
            repeat_pick(current,245)
        form.find_element('tag name','input').send_keys('Did I reach the change requested before the retry? If I fell short, by how much?')
        form.find_element('tag name','button').click()
        goal_answer=wait.until(lambda _:next((p.text for p in current.find_elements('css selector','section > p') if 'Did I reach' in p.text and ' — ' in p.text),None))
        grid_verdict=current.find_elements('class name','tap-verdict')[-1].text
        print(goal_answer,grid_verdict,flush=True)
        if repeat_test:
            assert 'uncertain' in goal_answer and 'span the target' in goal_answer and 'All two-pixel grid placements fell short' in grid_verdict,goal_answer
            for caption in ('Inspect earlier repeat taps','Inspect original and repeat taps'):
                current.find_element('xpath',f'.//button[text()="{caption}"]').click()
                assert b.switch_to.active_element.get_attribute('class')=='repeat-comparison'
        elif close:
            assert 'changes with tap placement' in grid_verdict and any(word in goal_answer.lower() for word in ('uncertain','placement','mixed','depending','varied')),goal_answer
        else:
            assert target in goal_answer and str(round(5+delta,1)) in goal_answer,goal_answer
        b.find_element('id','clear-board').click()
        wait.until(lambda _:'cleared' in b.find_element('id','board-status').text)
        assert not b.find_element('id','fit-board').is_enabled()
        button('Mark a wrist in both frames').click()
        wait.until(lambda _:'Choose the fitted calibration' in b.find_element('id','paired').text)
        b.find_element('id','download-timing').click()
        timing_path=Path(tmp)/'dancecoach-room-timing.json'
        wait.until(lambda _:timing_path.exists())
        timing=json.loads(timing_path.read_text())
        if repeat_test:
            original,retry=timing['manual_wrists']
            first=[original['floor']['signed_height_cm'],original['repeat']['signed_height_cm']]
            last=[retry['floor']['signed_height_cm'],retry['repeat']['signed_height_cm']]
            changes=[round(a-b,1) for a in first for b in last]
            assert min(changes)<float(target)<=max(changes)
            assert f'{min(changes):g} to {max(changes):g} cm' in goal_answer
            assert 'data:image/' not in timing_path.read_text()
            form.find_element('xpath','.//button[text()="Correct identity · different dancers"]').click()
            assert not form.find_element('css selector','option[value="1"]').is_enabled()
            assert Select(form.find_element('tag name','select')).first_selected_option.get_attribute('value')==''
            assert 'Superseded after dancer identity correction.' in current.text
            followup='Why can we no longer compare this wrist with the earlier request?'
            form.find_element('tag name','input').send_keys(followup)
            form.find_element('xpath','.//button[text()="Ask coach"]').click()
            correction_answer=wait.until(lambda _:next((p.text for p in current.find_elements('css selector','section > p') if followup+' — ' in p.text),None))
            assert 'dancer' in correction_answer.lower() and any(word in correction_answer.lower() for word in ('different','another','other dancer')),correction_answer
            b.find_element('id','download-wrists').click()
            bundle_path=Path(tmp)/'dancecoach-wrist-review.json'
            wait.until(lambda _:bundle_path.exists())
            bundle=json.loads(bundle_path.read_text())
            for row,imgs,n in zip(bundle['manual_wrists'],[(image,shifted),moved],[19,20],strict=True):
                assert row['frames']==[n,n]
                for jpeg,img in zip(row['camera_images'],imgs,strict=True):
                    assert base64.b64decode(jpeg.split(',')[1])==cv2.imencode('.jpg',img)[1].tobytes()
            b.find_element('id','close').click()
            wait.until(lambda _:not b.find_element('id','close').is_displayed())
        exported=timing['board_checks']
        assert [row['passed'] for row in exported]==[True,False,True]
        b.switch_to.new_window('tab')
        try:
            b.get('https://arpa.net.ai/dancecoach/10/review/')
            b.find_element('id','timing').send_keys(str(timing_path))
            wait.until(lambda _:'Camera 1 frame 17 and camera 2 frame 17 · failed' in b.find_element('id','results').text)
            wait.until(lambda _:'81/81 two-pixel grid samples reconstructed' in b.find_element('id','results').text)
            if repeat_test:
                wait.until(lambda _:'The readings span the target; outcome uncertain.' in b.find_element('id','results').text)
                assert not b.find_elements('css selector','#results details figure canvas')
                b.find_element('id','timing').send_keys(str(bundle_path))
                wait.until(lambda _:b.execute_script("return [...document.querySelectorAll('#results details figure canvas')].filter(c=>c.width===480 && c.height===360).length===4"))
                result=b.find_element('id','results')
                assert 'Different dancers. The comparison was withdrawn.' in result.text
                assert 'The readings span the target; outcome uncertain.' not in result.text
                result.find_element('xpath','.//summary[text()="Inspect superseded answers"]').click()
                assert 'Did I reach the change' in result.text
                for panel in b.find_elements('xpath','//summary[starts-with(text(),"Inspect camera frames")]'):
                    panel.click()
                for c in b.find_elements('css selector','#results details figure canvas'):
                    assert c.is_displayed()
                    assert b.execute_script("""const c=arguments[0],p=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
                        let yellow=false,cyan=false;
                        for(let i=0;i<p.length;i+=4){yellow ||= p[i]===255 && p[i+1]===255 && p[i+2]===0;
                        cyan ||= p[i]===0 && p[i+1]===255 && p[i+2]===255;}return cyan && yellow;""",c)
                assert retry['retry_checks'][-1]['goal_id']==original['requested_change']['id']
                for h in (first[1],last[1]):
                    wait.until(lambda _:f'Repeat floor height {h:.1f} cm' in b.find_element('id','results').text)
            wait.until(lambda _:f'Requested from frames 19 / 19: lower by at least {target} cm' in b.find_element('id','results').text)
            wait.until(lambda _:f'signed floor height {height:.1f} cm (board frames 18 / 18)' in b.find_element('id','results').text)
        finally:
            b.close();b.switch_to.window(b.window_handles[0])
        (here/('reviewer-retry.json' if repeat_test else 'close-target.json' if close else 'browser.json')).write_text(json.dumps(dict(poses=15,scale_mm=25,known_baseline_mm=80,known_plane_depth_cm=35,
              status=status,reading=reading,cleared_fit_verified=True,external_files_selected=False,downloaded_holdout=saved['held_out'],known_height_cm=physical_height,estimated_height_cm=height,floor_answer=answer,comparison_answer=comparative_answer,goal_answer=goal_answer,identity_correction_followup=correction_answer if repeat_test else None,post_close_original_jpegs_and_overlays_verified=repeat_test,repeat_heights_cm=[first,last] if repeat_test else None,tap_verdict=grid_verdict,delta_cm=delta,rechecks=exported,failed_fit_blocked_wrist=True,offline_recheck_verified=True),indent=2)+'\n')
    finally:
        if b.find_element('id','close').is_displayed():b.find_element('id','close').click()
