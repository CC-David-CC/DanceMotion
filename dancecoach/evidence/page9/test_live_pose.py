"""Test the deployed viewer overlay with a public human-pose fixture and a blank frame."""
from io import BytesIO
import hashlib
import re
import json
from pathlib import Path
from urllib.parse import urlsplit, parse_qs
from PIL import Image
import requests
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

root = Path(__file__).resolve().parents[2]
photo = root/'observer/live-pose/pose.jpg'
url = 'https://arpa.net.ai/dancecoach/9/live/'
options = webdriver.ChromeOptions()
options.add_argument('--headless=new')
options.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as browser:
    browser.get(url)
    browser.find_element('id','pose').click()
    browser.find_element('id','create').click()
    wait = WebDriverWait(browser,20)
    link = wait.until(lambda b:b.find_element('css selector','#views a'))
    params = parse_qs(urlsplit(link.get_attribute('href')).fragment)
    endpoint = 'https://arpa.net.ai/dancecoach/private/rooms/'+params['room'][0]+'/1'
    headers = {'Authorization':'Bearer '+params['key'][0],'Content-Type':'image/jpeg'}
    samples = []
    try:
        browser.find_element('xpath','//*[@id="change"]/ancestor::details/summary').click()
        browser.find_element('id','change').send_keys('Raise the left wrist.')
        for name,image,expected in [('person',Image.open(photo),'6 visible arm landmarks'),('blank',Image.new('RGB',(480,320)),'No pose detected')]:
            image.thumbnail((480,480))
            jpeg = BytesIO()
            image.save(jpeg,'JPEG',quality=75)
            timing={}
            if name=='person':
                clock=requests.get(endpoint+'/clock',headers=headers)
                clock.raise_for_status()
                timing={'X-Draw-Room-Ms':str(clock.json()['room_ms']),'X-Clock-Error-Ms':'5'}
            r = requests.put(endpoint,data=jpeg.getvalue(),headers={**headers,**timing})
            r.raise_for_status()
            label = wait.until(lambda b:(s if expected in (s:=b.find_element('css selector','#views p').text) else None))
            colors = browser.execute_script("""
              const c=document.querySelector('canvas'), p=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
              let n=0;for(let i=0;i<p.length;i+=4) if(p[i]===96 && p[i+1]===225 && p[i+2]===204)n++;return n;""")
            assert (colors>0)==(name=='person')
            if name=='person':
                browser.find_element('id','baseline').click()
                wait.until(lambda b:'original frame 1' in b.find_element('id','request-label').text)
            samples.append(dict(input=name,screen=label,teal_overlay_pixels=colors))
        chat=browser.find_element('id','chat')
        for question, expected_frame, term in [
                ('Did the pose estimator detect anyone in the latest frame?',2,'no'),
                ('In the earlier frame, did it find my left wrist?',1,'wrist')]:
            chat.find_element('tag name','textarea').send_keys(question)
            count=len(browser.find_elements('css selector','#answers article'))
            chat.find_element('tag name','button').click()
            wait.until(lambda b:len(b.find_elements('css selector','#answers article'))>count)
            article=browser.find_elements('css selector','#answers article')[-1]
            assert term in article.find_element('tag name','p').text.lower(),article.text
            citation=next(e for e in article.find_elements('tag name','button') if f'frame {expected_frame} ' in e.text)
            if expected_frame==1:
                ages=re.search(r'Frame 1 age since phone sampling · at question ([0-9.]+) s · at answer ([0-9.]+) s · clock uncertainty ±5 ms',article.text)
                assert ages and float(ages[2])>=float(ages[1])>0,article.text
            else:
                assert 'Frame 2 · phone sampling age unknown.' in article.text
            citation.click()
            wait.until(lambda b:f'frame {expected_frame} ' in b.find_element('css selector','#evidence figcaption').text)
            visual=browser.execute_script("""
                const c=document.querySelector('#evidence canvas'), a=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
                return a.some((v,i)=>i%4!==3 && v>50);""")
            assert visual==(expected_frame==1)
            samples.append(dict(question=question,reply=article.text,original_frame=expected_frame))
        person=Image.open(photo).convert('RGB').resize((240,160))
        pair=Image.new('RGB',(480,160))
        pair.paste(person,(0,0))
        pair.paste(person,(240,0))
        jpeg=BytesIO()
        pair.save(jpeg,'JPEG',quality=85)
        requests.put(endpoint,data=jpeg.getvalue(),headers=headers).raise_for_status()
        label=wait.until(lambda b:(s if 'Multiple poses detected' in (s:=b.find_element('css selector','#views p').text) else None))
        browser.find_element('xpath','//button[text()="Inspect both poses in frame 3"]').click()
        poses=wait.until(lambda b:b.find_elements('css selector','#views section section > button'))
        fractions=[]
        selected_captions=[]
        for i,button in enumerate(poses):
            button.click()
            assert f'frame 3 · pose {i+1}' in browser.find_element('css selector','#views section section p').text
            caption=browser.find_element('css selector','#views section section p').text
            assert 'Left wrist' in caption and 'Right wrist' in caption and 'projected arm lengths' in caption
            selected_captions.append(caption)
            fractions.append(browser.execute_script("""
                const c=document.querySelector('#views section section canvas');
                const {data}=c.getContext('2d').getImageData(0,0,c.width,c.height);
                let left=0,total=0;
                for(let i=0;i<data.length;i+=4){
                  if(data[i]===96 && data[i+1]===225 && data[i+2]===204){total++;if((i/4)%c.width<c.width/2)left++;}
                }
                return total?left/total:null;
            """))
        assert sorted(fractions)==[0,1],fractions
        browser.find_element('id','retry').click()
        wait.until(lambda b:'cannot attribute the wrist movement' in b.find_element('id','comparison').text)
        browser.find_element('id','baseline').click()
        wait.until(lambda b:'Multiple poses' in b.find_element('id','chat-status').text)
        chat.find_element('tag name','textarea').send_keys('Which person raised the left wrist in frame 3? Can you tell whose wrist it was?')
        chat.find_element('tag name','button').click()
        wait.until(lambda b:len(b.find_elements('css selector','#answers article'))==3)
        article=browser.find_elements('css selector','#answers article')[-1]
        answer=article.find_element('tag name','p').text
        assert any(term in answer.lower() for term in ['cannot','uncertain','unable','unknown','unavailable','could not']),answer
        citation=next(e for e in article.find_elements('tag name','button') if 'frame 3 ' in e.text)
        citation.click()
        wait.until(lambda b:'frame 3 ' in b.find_element('css selector','#evidence figcaption').text)
        blank=BytesIO()
        Image.new('RGB',(480,160)).save(blank,'JPEG')
        requests.put(endpoint,data=blank.getvalue(),headers=headers).raise_for_status()
        wait.until(lambda b:b.find_element('css selector','#views p').text.startswith('Frame 4'))
        poses[0].click()
        assert 'frame 3 · pose 1' in browser.find_element('css selector','#views section section p').text
        pose_form=browser.find_element('css selector','#views section section form')
        pose_answers=[]
        for i,button in enumerate(poses):
            button.click()
            assert not browser.find_elements('css selector','#views section section div p')
            pose_form.find_element('tag name','input').send_keys('How high is this pose’s right wrist relative to its shoulder in projected arm lengths?')
            pose_form.find_element('tag name','button').click()
            reply=wait.until(lambda b:b.find_element('css selector','#views section section div p')).text
            assert 'above' in reply.lower() and f'frame 3, pose {i+1}' in reply,reply
            value=re.search(r'(\d+\.\d+) projected arm lengths',reply)
            shown=re.search(r'Right wrist (\d+\.\d+) projected arm lengths',selected_captions[i])
            assert value and shown and abs(float(value[1])-float(shown[1]))<0.006,(reply,selected_captions[i])
            pose_answers.append(reply)
        poses[0].click()
        assert browser.find_element('css selector','#views section section div p').text==pose_answers[0]
        pose_form.find_element('tag name','input').send_keys('How many centimeters is that?')
        pose_form.find_element('tag name','button').click()
        followup=wait.until(lambda b:(rows[-1].text if len(rows:=b.find_elements('css selector','#views section section div p'))==2 else None))
        assert any(term in followup.lower() for term in ('unknown','cannot','unable','unavailable','no physical','not possible','not available')),followup
        samples.append(dict(selected_pose_followup=followup,selected_pose_answers=pose_answers,selected_captions=selected_captions,selected_overlay_left_fractions=fractions,frozen_after_frame=4,input='Two side-by-side copies of the public pose photo',screen=label,answer=answer,
                            ambiguous_retry_withheld=True,ambiguous_baseline_rejected=True,replayed_frame=3))
    finally:
        browser.find_element('id','close').click()
        wait.until(lambda b:'Room closed' in b.find_element('css selector','[role=status]').text)
    evidence=dict(url=url,model_sha256=hashlib.sha256((photo.parent/'pose_landmarker_lite.task').read_bytes()).hexdigest(),
                  image_sha256=hashlib.sha256(photo.read_bytes()).hexdigest(),samples=samples)
    Path(__file__).with_name('live-pose-browser.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print(evidence)
