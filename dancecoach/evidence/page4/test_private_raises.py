"""Submit the public exercise excerpt as a new private take and replay its second raise."""
import hashlib
import json
from pathlib import Path
import time
import requests
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

root=Path(__file__).resolve().parents[2]
origin='https://arpa.net.ai'
api=origin+'/dancecoach/private/takes'
media=(root/'site/9/jacks.mp4').read_bytes()
session=requests.Session()
r=session.post(api,data=media,headers={'Content-Type':'video/mp4','Origin':origin,'X-Content-Sha256':hashlib.sha256(media).hexdigest()})
r.raise_for_status()
take=api+'/'+r.json()['id']
try:
    session.post(take+'/analysis').raise_for_status()
    for _ in range(120):
        status=session.get(take+'/analysis').json()['status']
        if status in ('ready','failed'):break
        time.sleep(2)
    assert status=='ready',status
    response=session.get(take+'/observations');response.raise_for_status()
    records=[json.loads(line) for line in response.text.splitlines()]
    data=records[0]['raise_analysis']
    assert requests.get(take+'/observations').status_code in (401,404)
    left=[e for e in data['events'] if e['side']=='left']
    assert len(left)==3,left
    options=webdriver.ChromeOptions()
    options.add_argument('--headless=new')
    options.add_argument('--no-sandbox')
    with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as b:
        b.get(origin+'/dancecoach/4/')
        b.add_cookie(dict(name='dancecoach_owner',value=session.cookies['dancecoach_owner'],path='/dancecoach/private',secure=True,httpOnly=True))
        b.refresh()
        wait=WebDriverWait(b,40)
        form=wait.until(lambda _:b.find_element('id','chat') if b.find_element('id','chat').is_displayed() else False)
        sample=next(r for r in records if 'left_wrist' in r.get('pose_sample',{}).get('points',{}))
        b.execute_script("const f=document.querySelector('#frame');f.value=arguments[0];f.dispatchEvent(new Event('input'))",sample['frame'])
        landmark=b.find_element('id','measurement').text
        xy=sample['pose_sample']['points']['left_wrist']
        assert 'Sampled landmark · left_wrist' in landmark and all(
            f'{v*s:.1f}' in landmark for v,s in zip(xy,sample['size'])),landmark
        form.find_element('tag name','textarea').send_keys('How many completed left wrist raises in my take? Show the second one.')
        form.find_element('tag name','button').click()
        btn=wait.until(lambda _:next((e for e in b.find_elements('css selector','#dialog button') if e.text=='Replay left raise 2'),None))
        answer=b.find_element('css selector','#dialog p').text
        assert '3' in answer or 'three' in answer.lower(),answer
        btn.click()
        end=left[1]['end_s']
        wait.until(lambda _:b.execute_script('const v=document.querySelector("video");return v.paused && Math.abs(v.currentTime-arguments[0])<.02',end))
        form.find_element('tag name','textarea').send_keys('Compare that second left raise to the first. How much higher or lower was the wrist in percentage points of image height? Show both repetitions.')
        form.find_element('tag name','button').click()
        wait.until(lambda _:len(b.find_elements('css selector','#dialog article'))==2)
        article=b.find_elements('css selector','#dialog article')[-1]
        comparison=' '.join(p.text for p in article.find_elements('tag name','p'))
        delta=left[1]['difference_from_previous_same_side_percentage_points']
        assert str(abs(delta)) in comparison and 'percentage point' in comparison.lower(),comparison
        shifted=left[1]['shifted_difference_from_previous_percentage_points']
        assert delta*shifted<0 and str(abs(shifted)) in comparison and 'uncertain' in comparison,comparison
        for i in (0,1):
            replay=next(e for e in article.find_elements('tag name','button') if e.text=='Replay left raise '+str(i+1))
            replay.click()
            wait.until(lambda _:b.execute_script('const v=document.querySelector("video");return v.paused && Math.abs(v.currentTime-arguments[0])<.02',left[i]['end_s']))
    result=dict(sampled_landmark=landmark, pose_detections=data['pose_detections'],pose_samples=data['pose_samples'],comparison= comparison, first=left[0],fixture='Three-second CC BY-SA public exercise excerpt submitted to a new browser-private account',
        samples=data['samples'],coverage=data['measured'],count=len(left),second=left[1],answer=answer)
finally:
    session.delete(take).raise_for_status()
    assert session.get(take+'/observations').status_code==404
Path(__file__).with_name('private-raises-browser.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)
