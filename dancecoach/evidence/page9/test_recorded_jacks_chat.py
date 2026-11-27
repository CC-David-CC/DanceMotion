"""Stream the first three seconds of the licensed exercise fixture to a deployed viewing tab."""
import argparse
from io import BytesIO
import json
import re
from pathlib import Path
import subprocess
import time
from urllib.parse import urlsplit, parse_qs

from PIL import Image
import requests
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--gap',action='store_true')
gap=parser.parse_args().gap
directory=Path(__file__).resolve().parent
video=directory.parents[1]/'fixtures/jumping-jacks/Jumping_jacks_and_burpees.webm'
raw=subprocess.check_output(['ffmpeg','-loglevel','error','-i',str(video),'-t','3','-vf','fps=10,scale=480:360','-pix_fmt','rgb24','-f','rawvideo','-'])
size=480*360*3
frames=[]
for i in range(0,30,2):
    out=BytesIO()
    Image.frombytes('RGB',(480,360),raw[i*size:(i+1)*size]).save(out,'JPEG',quality=75)
    frames.append(out.getvalue())
options=webdriver.ChromeOptions()
options.add_argument('--headless=new')
options.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as b:
    b.get('https://arpa.net.ai/dancecoach/9/live/')
    wait=WebDriverWait(b,30,poll_frequency=.1)
    b.find_element('id','pose').click()
    b.find_element('id','create').click()
    params=parse_qs(urlsplit(wait.until(lambda d:d.find_element('css selector','#views a')).get_attribute('href')).fragment)
    endpoint='https://arpa.net.ai/dancecoach/private/rooms/'+params['room'][0]+'/1'
    session=requests.Session()
    headers={'Authorization':'Bearer '+params['key'][0],'Content-Type':'image/jpeg'}
    try:
        start=time.monotonic()
        for i,jpeg in enumerate(frames):
            if gap and i==7:
                time.sleep(2)
                start+=2
            time.sleep(max(0,start+i*.2-time.monotonic()))
            stamp=session.get(endpoint+'/clock',headers=headers,timeout=10).json()['room_ms'] if gap else None
            frame_headers={**headers,'X-Draw-Room-Ms':str(stamp),'X-Clock-Error-Ms':'2'} if gap else headers
            session.put(endpoint,headers=frame_headers,data=jpeg,timeout=10).raise_for_status()
            wait.until(lambda d:d.find_element('css selector','#views p').text.startswith(f'Frame {i+1} ·'))
        wait.until(lambda d:'Frame 15 ·' in d.find_element('css selector','#views p').text)
        form=b.find_element('id','chat')
        form.find_element('tag name','textarea').send_keys('How many completed left wrist raises did you observe? Show the peak of the second one.')
        form.find_element('tag name','button').click()
        try:
            article=wait.until(lambda d:d.find_element('css selector','#answers article'))
        except Exception:
            print('Chat status:',b.find_element('id','chat-status').text,flush=True)
            raise
        answer=article.find_element('tag name','p').text
        links=[e for e in article.find_elements('tag name','button') if e.text.startswith('Replay left raise')]
        result=dict(camera='recorded front view in the live relay',offered_frames=15,offered_hz=5,visual_reference_count=3,answer=answer,replays=[e.text for e in links])
        if gap:
            assert re.search(r'\b(2|two)\b',answer,re.I) and 'frame12' in answer.replace(' ',''),answer
            assert all('6–9' not in e.text for e in links)
            after=next(e for e in links if 'frames 10–14' in e.text)
            after.click()
            wait.until(lambda d:'frame 14 · phone sampling timing' in d.find_element('css selector','#evidence figcaption').text)
            gap_note=next(p.text for p in article.find_elements('tag name','p') if 'Raise counting restarted at frame 8' in p.text)
            assert 'from frame 7' in gap_note and '±4 ms' in gap_note,gap_note
            result.update(observed_gap=gap_note,gap_after_frame=7,added_sampling_gap_s=2,verified_second_peak_frame=12,verified_replay=[10,14])
            (directory/'recorded-jacks-gap-chat.json').write_text(json.dumps(result,indent=2)+'\n')
            print(result)
            raise SystemExit(0)
        assert ('3' in answer or 'three' in answer.lower()) and 'frame8' in answer.replace(' ',''),answer
        second=next(e for e in links if 'frames 6–9' in e.text)
        second.click()
        wait.until(lambda d:'frame 9 · server receipt timing' in d.find_element('css selector','#evidence figcaption').text)
        result['second_replay_verified']=[6,9]
        # Advance past both the 24-image laptop window and 48-observation server window.
        blank=BytesIO()
        Image.new('RGB',(480,360)).save(blank,'JPEG')
        for seq in range(16,66):
            session.put(endpoint,headers=headers,data=blank.getvalue(),timeout=10).raise_for_status()
            wait.until(lambda d:d.find_element('css selector','#views p').text.startswith(f'Frame {seq} ·'))
        form.find_element('tag name','textarea').send_keys('Show me the earlier peak of the second left wrist raise you cited. Which frame was it?')
        form.find_element('tag name','button').click()
        later=wait.until(lambda d:(items[-1] if len(items:=d.find_elements('css selector','#answers article'))==2 else None))
        answer=later.find_element('tag name','p').text
        assert '8' in answer and not re.search(r'no earlier peak|unsupported|no completed|unknown',answer,re.I),answer
        next(e for e in later.find_elements('tag name','button') if 'frame 8 ' in e.text).click()
        wait.until(lambda d:'frame 8 ' in d.find_element('css selector','#evidence figcaption').text)
        next(e for e in later.find_elements('tag name','button') if 'frames 6–9' in e.text).click()
        wait.until(lambda d:'frame 9 · server receipt timing' in d.find_element('css selector','#evidence figcaption').text)
        result.update(latest_frame=65,recall_answer=answer,recalled_peak_frame=8,recalled_replay_frames=[6,9])
        (directory/'recorded-jacks-chat.json').write_text(json.dumps(result,indent=2)+'\n')
        print(result)
    finally:
        b.find_element('id','close').click()
