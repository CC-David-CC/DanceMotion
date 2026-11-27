"""Supply portrait and landscape JPEGs on the same private camera slot."""
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit,parse_qs
import argparse
from tempfile import TemporaryDirectory
import json
from PIL import Image,ImageOps
import requests
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait, Select

parser=argparse.ArgumentParser()
parser.add_argument('--shifted',action='store_true')
shifted=parser.parse_args().shifted
here=Path(__file__).resolve().parent
options=webdriver.ChromeOptions()
options.add_argument('--headless=new')
options.add_argument('--no-sandbox')
photo=Image.open(here.parents[1]/'observer/live-pose/pose.jpg').convert('RGB')
with TemporaryDirectory(dir=Path.home()) as tmp, webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as browser:
    browser.execute_cdp_cmd("Browser.setDownloadBehavior",dict(behavior="allow",downloadPath=tmp))
    wait=WebDriverWait(browser,35)
    browser.get('https://arpa.net.ai/dancecoach/10/')
    for name,value in [('phrase','Raise the left wrist.'),('minimum','0.1'),('uncertainty','0.02'),('basis','Scripted timing fixture')]:
        browser.find_element('name',name).send_keys(value)
    browser.find_element('css selector','#setup button').click()
    def click(name):browser.find_element('id',name).click()
    click('create')
    try:
        link=wait.until(lambda b:b.find_element('css selector','#views a')).get_attribute('href')
        keys=parse_qs(urlsplit(link).fragment)
        endpoint='https://arpa.net.ai/dancecoach/private/rooms/'+keys['room'][0]+'/1'
        headers={'Authorization':'Bearer '+keys['key'][0],'Content-Type':'image/jpeg','X-Camera-Source':'1'*32}
        seq=0
        for phase,size in [('original',(480,360)),('retry',(480,360) if shifted else (360,480))]:
            buf=BytesIO()
            image=ImageOps.pad(photo,size)
            if shifted and phase=='retry':
                image=image.transform(size,Image.Transform.AFFINE,(1,0,-30,0,1,0))
            image.save(buf,'JPEG')
            click('begin-'+phase)
            for _ in range(3):
                seq+=1
                requests.put(endpoint,headers=headers,data=buf.getvalue(),timeout=10).raise_for_status()
                wait.until(lambda b:b.find_element('css selector','#views section > p').text.startswith(f'Frame {seq} ·'))
            click('end-interval')
            wait.until(lambda b:b.find_element('id','begin-original').is_enabled())
        if shifted:
            browser.find_element('css selector','#framing-review summary').click()
            wait.until(lambda b:len(b.find_elements('css selector','#framing-review select'))==2)
            for index,frame in enumerate((2,6)):
                select=browser.find_elements('css selector','#framing-review select')[index]
                Select(select).select_by_value(str(frame))
                wait.until(lambda b:b.find_elements('css selector','#framing-review canvas')[index].get_attribute('data-frame')==str(frame))
            assert browser.execute_script("return [...document.querySelectorAll('#framing-review canvas')].every(c=>c.width===480 && c.height===360)")
            live_images=browser.execute_script("return [...document.querySelectorAll('#framing-review canvas')].map(c=>c.toDataURL())")
            assert len(set(live_images))==2
        Select(browser.find_element('id','view-status')).select_by_value('changed' if shifted else 'setup')
        displayed=browser.find_element('id','interval-result').text
        form=browser.find_element('id','phrase-chat')
        form.find_element('tag name','textarea').send_keys('Did the left wrist reach the requested increase in the retry? Compare both peaks.')
        form.find_element('tag name','button').click()
        answer=wait.until(lambda b:b.find_element('css selector','#phrase-answers article p')).text
        for text in (displayed,answer):
            if shifted:
                assert 'reviewer reported a changed view' in text and 'cannot be judged' in text,text
            else:
                assert 'primary image orientation changed' in text and 'uncertain' in text,text
        for name in ('original','retry'):
            browser.find_element('xpath',f'//button[starts-with(text(),"Replay {name}")]').click()
            wait.until(lambda b:name in b.find_element('id','interval-caption').text)
        if shifted:
            form.find_element('tag name','textarea').send_keys('Which two frames did the reviewer inspect to judge the camera framing?')
            form.find_element('tag name','button').click()
            articles=wait.until(lambda b: (a if len(a:=b.find_elements('css selector','#phrase-answers article'))==2 else None))
            followup=articles[-1].find_element('tag name','p').text
            assert '2' in followup and '6' in followup,followup
            for kind,frame in [('original',2),('retry',6)]:
                articles[-1].find_element('xpath',f'.//button[starts-with(text(),"Inspect {kind} framing")]').click()
                wait.until(lambda b:f'{kind} · camera 1 · frame {frame} ·' in b.find_element('id','interval-caption').text)
            rubric=browser.find_element('css selector','#phrase-answers article form')
            rubric.find_element('xpath','ancestor::details[1]/summary').click()
            for field in ('evidence','change','wording'):
                Select(rubric.find_element('name',field)).select_by_value('uncertain')
            rubric.find_element('name','reason').send_keys('Scripted framing test')
            rubric.find_element('css selector','[data-include-images]').click()
            rubric.find_element('css selector','input[type=submit]').click()
            click('download-timing')
            rating=Path(tmp)/'dancecoach-answer-review.json'
            timing=Path(tmp)/'dancecoach-room-timing.json'
            wait.until(lambda b:rating.exists() and timing.exists())
            saved=json.loads(rating.read_text())
            assert saved['view_review_frames']==dict(original=2,retry=6,camera=1)
            click('close')
            browser.get('https://arpa.net.ai/dancecoach/10/review/')
            browser.execute_cdp_cmd('Network.enable',{})
            browser.execute_cdp_cmd('Network.emulateNetworkConditions',dict(offline=True,latency=0,uploadThroughput=0,downloadThroughput=0))
            for key,path in [('timing',timing),('teacher',rating)]:
                browser.find_element('id',key).send_keys(str(path))
            wait.until(lambda b:'camera 1, original frame 2, retry frame 6' in b.find_element('id','results').text)
            browser.find_element('xpath','//summary[text()="Inspect the saved framing judgment"]').click()
            frames=wait.until(lambda b: nodes if len(nodes:=b.find_elements('css selector','#results details.wrist-review canvas:not([hidden])'))==2 else None)
            assert [c.get_attribute('aria-label') for c in frames]==['original · camera 1 · frame 2','retry · camera 1 · frame 6']
            offline_images=[browser.execute_script("return arguments[0].toDataURL()",c) for c in frames]
            assert offline_images==live_images
            # Exercise the renderer with the same matched review and missing or inconsistent image references.
            checks=browser.execute_async_script('''
              const [record,turn,done]=arguments;
              import('./replay.js').then(({showSavedReplay})=>{
                const scenarios=['text only','different frame','wrong camera','missing image'];
                const counts=scenarios.map(scenario=>{
                  const review=structuredClone(record);
                  if(scenario==='text only')delete review.replay_media;
                  if(scenario==='different frame')review.view_review_frames.original=1;
                  if(scenario==='wrong camera')review.view_review_frames.camera=2;
                  if(scenario==='missing image')delete review.replay_media.images['1/6'];
                  const container=document.createElement('section');
                  showSavedReplay(container,review,turn,[]);
                  return container.querySelectorAll('details.wrist-review').length;
                });
                done(counts);
              }).catch(e=>done(String(e)));
            ''',saved,json.loads(timing.read_text())['phrase_questions'][0])
            assert checks==[0,0,0,0],checks
            (here/'shifted-capture-browser.json').write_text(json.dumps(dict(fixture='Landscape image translated 30 pixels between phrases on a single camera slot.',
                display=displayed,answer=answer,followup=followup,reviewed_frames=saved['view_review_frames'],offline_review=True,offline_images_match_live=True,unavailable_or_mismatched_pairs_hidden=True),indent=2)+'\n')
        else:
            (here/'rotated-capture-browser.json').write_text(json.dumps(dict(
                fixture='One private sender slot and source tag, padded pose image, three landscape and three portrait frames.',
                local=displayed,answer=answer,both_replayed=True),indent=2)+'\n')
    finally:
        if browser.find_elements('id','close') and browser.find_element('id','close').is_displayed():click('close')
