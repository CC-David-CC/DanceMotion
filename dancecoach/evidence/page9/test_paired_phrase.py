"""Exercise paired phrase replay with two camera feeds and controlled clock uncertainty."""
from io import BytesIO
import json
from pathlib import Path
import time
from urllib.parse import parse_qs,urlsplit

from PIL import Image
import requests
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

opts=webdriver.ChromeOptions()
opts.add_argument('--headless=new')
opts.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=opts) as b:
    b.get('https://arpa.net.ai/dancecoach/9/live/')
    wait=WebDriverWait(b,20,poll_frequency=.05)
    def click(id_): b.find_element('id',id_).click()
    click('pose');click('create')
    links=wait.until(lambda d:d.find_elements('css selector','#views a'))
    keys=[parse_qs(urlsplit(a.get_attribute('href')).fragment) for a in links]
    path='https://arpa.net.ai/dancecoach/private/rooms/'+keys[0]['room'][0]
    headers=[{'Authorization':'Bearer '+k['key'][0],'Content-Type':'image/jpeg'} for k in keys]
    def submit(slot,seq,stamp,color,error):
        buf=BytesIO()
        if color in ('person','pair'):
            image=Image.open(Path(__file__).resolve().parents[2]/'observer/live-pose/pose.jpg').convert('RGB')
            image.thumbnail((480,480))
            if color=='pair':
                tile=image.resize((240,160));image=Image.new('RGB',(480,160))
                image.paste(tile,(0,0));image.paste(tile,(240,0))
        else:
            image=Image.new('RGB',(96,64),color)
        image.save(buf,'JPEG')
        requests.put(path+'/'+str(slot),headers={**headers[slot-1],'X-Draw-Room-Ms':str(stamp),
                     'X-Clock-Error-Ms':str(error)},data=buf.getvalue(),timeout=10).raise_for_status()
        wait.until(lambda d:d.find_elements('css selector','#views > section > p:first-of-type')[slot-1].text.startswith(f'Frame {seq} ·'))
    try:
        b.find_element('css selector','#phrases summary').click()
        click('begin-original')
        time.sleep(.8)
        stamp=requests.get(path+'/1/clock',headers=headers[0]).json()['room_ms']-150
        submit(1,1,stamp,'red',2)
        submit(2,1,stamp+10,'person',3)
        time.sleep(.7)
        later=requests.get(path+'/1/clock',headers=headers[0]).json()['room_ms']-150
        submit(2,2,later-200,'green',70)
        submit(1,2,later,'red',2)
        click('end-interval')
        wait.until(lambda d:d.find_element('id','play-original').is_enabled())
        note=b.find_element('id','interval-note').text
        assert 'Camera 2 paired on 1/2' in note,note
        click('play-original')
        wait.until(lambda d:d.find_element('id','interval-other').is_displayed())
        paired=b.find_element('id','interval-other').text
        assert 'Camera 2 · frame 1' in paired and '10 ms' in paired and '±5 ms' in paired,paired
        assert 'left wrist and shoulder measured' in paired,paired
        overlay=b.execute_script("""
            const c=document.querySelector('#interval-other canvas'), p=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
            let count=0;for(let i=0;i<p.length;i+=4)if(p[i]===96 && p[i+1]===225 && p[i+2]===204)count++;
            return count;
        """)
        assert overlay>30,overlay
        wait.until(lambda d:'no paired camera sample' in d.find_element('id','interval-caption').text)
        assert not b.find_element('id','interval-other').is_displayed()
        form=b.find_element('id','phrase-chat')
        form.find_element('tag name','textarea').send_keys('In which camera and frame could you measure the left wrist relative to its shoulder when the primary view missed it?')
        form.find_element('tag name','button').click()
        reply=wait.until(lambda d:d.find_element('css selector','#phrase-answers article p')).text
        assert 'camera 2' in reply.lower() and 'frame 1' in reply.lower(),reply
        citation=b.find_element('xpath','//button[text()="Inspect camera 2 · frame 1"]')
        citation.click()
        wait.until(lambda d:d.find_element('id','interval-other').is_displayed())
        citation_label=citation.text
        form.find_element('tag name','textarea').send_keys('At that paired instant, was camera 1 missing its frame, or did it capture a frame where the wrist could not be measured? Which primary frame was it?')
        form.find_element('tag name','button').click()
        def followup_answer(driver):
            articles=driver.find_elements('css selector','#phrase-answers article')
            if len(articles)<2:return None
            return next((a.find_element('tag name','p').text for a in articles if a.find_element('tag name','p').text!=reply),None)
        distinction=wait.until(followup_answer)
        assert 'frame 1' in distinction.lower() and 'wrist' in distinction.lower(),distinction
        assert any(word in distinction.lower() for word in ('captured','retained','provided','present','supplied','recorded','available frame')),distinction
        click('begin-retry')
        time.sleep(.8)
        now=requests.get(path+'/1/clock',headers=headers[0]).json()['room_ms']-150
        submit(1,3,now,'red',2)
        submit(2,3,now+10,'pair',3)
        submit(1,4,now+40,'red',2)
        click('end-interval')
        wait.until(lambda d:d.find_element('id','play-retry').is_enabled())
        retry_note=b.find_element('id','interval-note').text
        assert 'Camera 2 paired on 1/2' in retry_note,retry_note
        click('play-retry')
        ambiguous=wait.until(lambda d:(s if 'two poses' in (s:=d.find_element('id','interval-other').text) else None))
        result=b.find_element('id','interval-result').text
        assert 'no measurable samples' in result,result
        Path(__file__).with_name('paired-phrase-browser.json').write_text(json.dumps(dict(
            fixture='Blank primary camera and public pose photo in paired companion, controlled phone sampling timestamps.',
            summary=note,paired_frame=paired,overlay_pixels=overlay,second_frame_gap_ms=200,combined_error_ms=72,
            stale_image_hidden=True,chat_answer=reply,missing_wrist_followup=distinction,citation=citation_label,ambiguous_companion=ambiguous,comparison=result,competing_primary_frames=retry_note),indent=2)+'\n')
    finally:click('close')
