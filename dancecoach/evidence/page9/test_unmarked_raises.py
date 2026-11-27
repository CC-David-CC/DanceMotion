"""Test the deployed viewer overlay with a public human-pose fixture and a blank frame."""
from io import BytesIO
import argparse
import json
import time
from pathlib import Path
from urllib.parse import urlsplit, parse_qs
from PIL import Image
import requests
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--timing', choices=('phone','mixed','receipt'), default='receipt')
parser.add_argument('--switch-camera',action='store_true')
args=parser.parse_args()
timing=args.timing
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
    try:

        elapsed=[0,200,400,600,800,1000,1200,1400,1600,2400,2550]
        if timing!='receipt':
            # Backdate fixture sample times relative to delivery to model queued frames.
            time.sleep(2.7)
            clock=requests.get(endpoint+'/clock',headers=headers)
            clock.raise_for_status()
            origin=clock.json()['room_ms']-2600
        def send(image,seq):
            jpeg=BytesIO()
            image.save(jpeg,'JPEG',quality=75)
            timing_headers={}
            if timing!='receipt' and (timing!='mixed' or seq!=10):
                timing_headers={'X-Draw-Room-Ms':str(origin+elapsed[seq-1]),'X-Clock-Error-Ms':'2'}
            if args.switch_camera:timing_headers['X-Camera-Source']=('a' if seq<3 else 'b')*32
            requests.put(endpoint,data=jpeg.getvalue(),headers={**headers,**timing_headers}).raise_for_status()
            wait.until(lambda b:b.find_element('css selector','#views p').text.startswith(f'Frame {seq} ·'))
        person=Image.open(photo)
        person.thumbnail((480,480))
        blank=Image.new('RGB',(480,320))
        low,high=person.rotate(-15),person.rotate(12)
        for seq,image in enumerate([low,high,high,low,high,blank,high,low,high,high,low],1):
            send(image,seq)
        chat=browser.find_element('id','chat')
        which='remaining' if args.switch_camera else 'second completed'
        chat.find_element('tag name','textarea').send_keys(f'How many completed left wrist raises were observed? Show the peak frame of the {which} raise.')
        chat.find_element('tag name','button').click()
        article=wait.until(lambda b:b.find_element('css selector','#answers article'))
        answer=article.text
        citations=article.find_elements('tag name','button')
        response=article.find_element('tag name','p').text.lower()
        if args.switch_camera:
            assert 'one' in response or '1 completed' in response,response
            assert 'restarted at frame 3 because camera source continuity was lost' in answer,answer
            assert not any('frames 1–4' in c.text for c in citations)
        else:assert 'two completed' in response or '2 completed' in response,response
        peak=next(c for c in citations if 'frame 9 ' in c.text)
        peak.click()
        wait.until(lambda b:'frame 9 ' in b.find_element('css selector','#evidence figcaption').text)
        replay=next(c for c in citations if c.text=='Replay left raise · frames 8–11')
        browser.execute_script("""
          window.draws=[];
          new MutationObserver(()=>{
            const caption=document.querySelector('#evidence figcaption').textContent;
            draws.push([performance.now(),caption]);
          }).observe(document.querySelector('#evidence figcaption'),{childList:true});
        """)
        replay.click()
        basis='phone sampling timing' if timing=='phone' else 'server receipt timing'
        wait.until(lambda b:'frame 11 · '+basis in b.find_element('css selector','#evidence figcaption').text)
        draws=browser.execute_script('return draws')
        assert len(draws)==4 and all('frame '+str(8+i)+' · '+basis in d[1] for i,d in enumerate(draws)),draws
        offsets=[round(d[0]-draws[0][0]) for d in draws]
        if timing=='phone':
            assert max(abs(a-b) for a,b in zip(offsets,[0,200,1000,1150]))<100,offsets
    finally:
        browser.find_element('id','close').click()
        wait.until(lambda b:'Room closed' in b.find_element('css selector','[role=status]').text)
    result=dict(fixture='Rotated public photo, two bracketed raises and one interrupted by a blank frame.',
                timing=basis,display_offsets_ms=offsets,answer=answer,**({'remaining_peak_frame':9,'remaining_replay':[8,11]} if args.switch_camera else {'second_peak_frame':9,'second_replay':[8,11]}))
    Path(__file__).with_name('unmarked-raises-camera-switch.json' if args.switch_camera else 'unmarked-raises-browser.json' if timing=='receipt' else 'unmarked-raises-'+timing+'-timing.json').write_text(json.dumps(result,indent=2)+'\n')
