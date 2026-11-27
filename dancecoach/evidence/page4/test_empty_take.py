"""Check that an empty upload never presents unconditional coordinates as a dancer."""
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import requests
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

base='https://arpa.net.ai/dancecoach'
with TemporaryDirectory() as tmp:
    clip=Path(tmp)/'empty.mp4'
    subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=c=gray:s=320x240:r=25:d=2',
                    '-c:v','libx264','-pix_fmt','yuv420p',str(clip)],check=True)
    media=clip.read_bytes()
session=requests.Session()
r=session.post(base+'/private/takes',data=media,headers={'Origin':'https://arpa.net.ai','Content-Type':'video/mp4',
                                                       'X-Content-SHA256':hashlib.sha256(media).hexdigest()})
r.raise_for_status()
url=base+'/private/takes/'+r.json()['id']
try:
    opts=webdriver.ChromeOptions()
    opts.add_argument('--headless=new')
    opts.add_argument('--no-sandbox')
    with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=opts) as b:
        b.get(base+'/4/')
        b.add_cookie(dict(name='dancecoach_owner',value=session.cookies['dancecoach_owner'],path='/dancecoach/private'))
        b.refresh()
        wait=WebDriverWait(b,120)
        wait.until(lambda d:d.find_element('id','analyze').is_enabled())
        b.find_element('id','analyze').click()
        wait.until(lambda d:'frames analyzed' in d.find_element('css selector','[role=status]').text)
        def reading(): return b.find_element('id','measurement').text
        status=b.find_element('css selector','[role=status]').text
        assert 'Pose detected in 0 of 20' in status,status
        sampled=reading()
        assert 'No pose detected' in sampled and 'px' not in sampled
        b.find_element('css selector','textarea').send_keys('Where was the dancer’s left wrist in the selected frame?')
        b.find_element('css selector','#chat button').click()
        turn=wait.until(lambda d:d.find_element('css selector','#dialog article'))
        answer=turn.find_element('tag name','p').text
        assert any(s in answer.lower() for s in ('no pose','not detected','unavailable','unknown','no dancer')),answer
        assert 'px' not in answer and 'pixels' not in answer,answer
        turn.find_element('css selector','button').click()
        b.execute_script("const f=document.querySelector('#frame');f.value=1;f.dispatchEvent(new Event('input'))")
        unsampled=reading()
        assert 'unavailable' in unsampled and 'px' not in unsampled
        b.find_element('id','diagnostic').click()
        diagnostic=reading()
        assert 'Raw checkpoint prediction' in diagnostic and 'px' in diagnostic
        rows=[json.loads(line) for line in session.get(url+'/observations').text.splitlines()]
        assert all(len(row['pixel_xy'])==32 for row in rows)
        Path(__file__).with_name('empty-take-browser.json').write_text(json.dumps(dict(fixture='2-second uniform gray video at 25 fps',
            status=status,sampled=sampled,unsampled=unsampled,answer=answer,diagnostic=diagnostic),indent=2)+'\n')
finally:
    session.delete(url).raise_for_status()
