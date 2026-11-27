"""Test the deployed viewer overlay with a public human-pose fixture and a blank frame."""
from io import BytesIO
import hashlib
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
    try:
        browser.find_element('css selector','summary').click()
        def send(image,seq):
            jpeg=BytesIO()
            image.save(jpeg,'JPEG',quality=75)
            requests.put(endpoint,data=jpeg.getvalue(),headers=headers).raise_for_status()
            wait.until(lambda b:b.find_element('css selector','#views p').text.startswith(f'Frame {seq} ·'))
        person=Image.open(photo)
        person.thumbnail((480,480))
        blank=Image.new('RGB',(480,320))
        send(person,1)
        change='Raise the left wrist higher relative to the left shoulder.'
        browser.find_element('id','change').send_keys(change)
        browser.find_element('id','baseline').click()
        wait.until(lambda b:change in b.find_element('id','request-label').text)
        for seq in range(2,51):
            send(blank,seq)
        def compare(seq):
            browser.find_element('id','retry').click()
            wait.until(lambda b: f'Retry · camera 1 · frame {seq} ·' in b.find_element('id','comparison').text)
            captions=browser.find_elements('css selector','#comparison figcaption')
            assert 'Original · camera 1 · frame 1 ·' in captions[0].text
            wait.until(lambda b:b.execute_script("return [...document.querySelectorAll('#comparison canvas')].every(c=>c.width===480)"))
            return browser.find_element('id','comparison').text
        missing=compare(50)
        assert 'cannot tell' in missing
        send(person,51)
        identical=compare(51)
        assert 'left' in identical.lower() and any(term in identical.lower() for term in ('same','unchanged','identical','no change','did not','no difference','equal')),identical
        send(person.rotate(12),52)
        rotated=compare(52)
        answer=browser.find_element('css selector','#comparison p').text.removeprefix('Requested change: '+change+' · ').lower()
        assert 'left wrist' in answer and 'shoulder' in answer and 'image' in answer,answer
        assert 'was achieved' not in answer and 'successfully raised' not in answer,answer
        send(blank,53)
        chat=browser.find_element('id','chat')
        chat.find_element('tag name','textarea').send_keys('Did I make the change I was asked for on the marked retry? Show me the evidence.')
        chat.find_element('tag name','button').click()
        article=wait.until(lambda b:b.find_element('css selector','#answers article'))
        followup=article.text
        assert 'left wrist' in followup.lower() and 'shoulder' in followup.lower(),followup
        assert '1.16% of image height above' in followup and '6.15% of image height above' in followup,followup
        citations=article.find_elements('tag name','button')
        assert [int(c.text.split('frame ')[1].split()[0]) for c in citations]==[1,52],followup
        for citation in citations:
            citation.click()
            wait.until(lambda b:b.find_element('css selector','#evidence figcaption').text==citation.text+' · original snapshot')
    finally:
        browser.find_element('id','close').click()
        wait.until(lambda b:'Room closed' in b.find_element('css selector','[role=status]').text)
    result=dict(requested_change=change,unmeasurable_retry=missing,identical_retry=identical,rotated_image_retry=rotated,followup=followup,processed_frames=53)
    Path(__file__).with_name('retry-browser.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
