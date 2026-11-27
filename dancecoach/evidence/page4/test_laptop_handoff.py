"""Review one private fixture on a second browser, then revoke its grant."""
import hashlib
import json
from pathlib import Path

import requests
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

root=Path(__file__).resolve().parents[2]
base='https://arpa.net.ai/dancecoach'
api=base+'/private/takes'
video=(root/'site/1/phrase-v2.mp4').read_bytes()
opts=webdriver.ChromeOptions()
opts.add_argument('--headless=new')
opts.add_argument('--no-sandbox')
owner_api=requests.Session()
uploads=[]
try:
    for _ in range(2):
        r=owner_api.post(api,data=video,headers={'Origin':'https://arpa.net.ai','Content-Type':'video/mp4',
                                                'X-Content-SHA256':hashlib.sha256(video).hexdigest()},timeout=20)
        r.raise_for_status()
        uploads.append(r.json()['id'])
    target,other=uploads
    with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=opts) as phone, webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=opts) as laptop:
        phone.get(base+'/3/')
        phone.add_cookie(dict(name='dancecoach_owner',value=owner_api.cookies['dancecoach_owner'],path='/dancecoach/private'))
        phone.refresh()
        item=WebDriverWait(phone,15).until(lambda d:next((li for li in d.find_elements('css selector','#takes li') if target[:8] in li.text),None))
        item.find_element('link text','Discuss this take').click()
        WebDriverWait(phone,20).until(lambda d:d.find_element('id','analyze').is_enabled())
        assert phone.find_element('id','take').get_attribute('value')==target
        phone.find_element('id','analyze').click()
        phone.back()
        def row():
            return next(li for li in phone.find_elements('css selector','#takes li') if target[:8] in li.text)
        row().find_element('xpath','.//button[text()="Create laptop review link"]').click()
        link=WebDriverWait(phone,10).until(lambda _:row().find_element('css selector','input').get_property('value'))
        laptop.get(link)
        wait=WebDriverWait(laptop,120)
        wait.until(lambda d:d.execute_script("return document.querySelector('video').readyState>=2"))
        assert 'ticket=' not in laptop.current_url and laptop.find_element('id','take').get_property('value')==target
        assert not laptop.find_element('id','analyze').is_displayed()
        laptop.refresh()
        wait.until(lambda d:'frames analyzed' in d.find_element('css selector','[role=status]').text)
        laptop.execute_script("const f=document.querySelector('#frame');f.value=96;f.dispatchEvent(new Event('input'));")
        laptop.find_element('css selector','#chat textarea').send_keys('Where is the estimated left wrist in this frame?')
        laptop.find_element('css selector','#chat button').click()
        citation=wait.until(lambda d:d.find_element('css selector','#dialog article button'))
        assert citation.text=='See 4.000 s'
        citation.click()
        wait.until(lambda d:d.execute_script("const v=document.querySelector('video');return !v.seeking && Math.abs(v.currentTime-4)<.02"))
        def status(path,method='GET',headers=None):
            return laptop.execute_async_script("const [url,method,headers,done]=arguments;fetch(url,{method,headers,cache:'no-store'}).then(r=>done(r.status))",path,method,headers or {})
        assert status(api+'/'+target+'/open-review','POST',{'Authorization':'Bearer '+link.split('ticket=')[1]})==403
        checks={key:status(api+'/'+path,method) for key,path,method in [
            ('other_take',other,'GET'),('delete_owning_copy',target,'DELETE'),
            ('submit_analysis',target+'/analysis','POST'),('create_another_link',target+'/review-link','POST')]}
        assert all(s in (401,403,404) for s in checks.values()),checks
        row().find_element('xpath','.//button[text()="Revoke laptop access"]').click()
        WebDriverWait(phone,15).until(lambda _:'Laptop access revoked.' in row().text)
        checks['revoked_media']=status(api+'/'+target)
        checks['revoked_measurements']=status(api+'/'+target+'/observations')
        assert checks['revoked_media']==checks['revoked_measurements']==401
        out=dict(fixture='phrase-v2.mp4',separate_browser_profiles=True,target_was_older_submission=True,
                 shared_replay_after_reload=True,citation_seconds=4,single_use_ticket_second_redemption=403,
                 access_checks=checks,source_media_retained_by_owner=owner_api.get(api+'/'+target).status_code==200)
        Path(__file__).with_name('laptop-handoff-browser.json').write_text(json.dumps(out,indent=2)+'\n')
finally:
    for take in uploads:
        owner_api.delete(api+'/'+take).raise_for_status()
