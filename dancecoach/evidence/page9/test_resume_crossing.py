"""Exercise reviewed reacquisition in a marked live rehearsal using known source layers."""
import json
from pathlib import Path
from urllib.parse import parse_qs,urlsplit
import requests
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

folder=Path(__file__).resolve().parent/'crossing'
truth=json.loads((folder/'results.json').read_text())['frames']
opts=webdriver.ChromeOptions()
for flag in ('--headless=new','--no-sandbox','--window-size=1280,950'):opts.add_argument(flag)
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=opts) as b:
    b.get('https://arpa.net.ai/dancecoach/9/live/')
    wait=WebDriverWait(b,18,poll_frequency=.05)
    def click(id_): b.find_element('id',id_).click()
    def button(label): return b.find_element('xpath','//button[text()="'+label+'"]')
    click('pose');click('search-second');click('create')
    link=wait.until(lambda d:d.find_element('css selector','#views a')).get_attribute('href')
    params=parse_qs(urlsplit(link).fragment)
    endpoint='https://arpa.net.ai/dancecoach/private/rooms/'+params['room'][0]+'/1'
    seq=0
    def send(i):
        global seq
        seq+=1
        requests.put(endpoint,data=(folder/f'{i:03}.jpg').read_bytes(),headers={'Authorization':'Bearer '+params['key'][0],
                     'Content-Type':'image/jpeg'},timeout=10).raise_for_status()
        wait.until(lambda d:d.find_element('css selector','#views p').text.startswith(f'Frame {seq} ·'))
    def select(i):
        button(f'Inspect both poses in frame {seq}').click()
        wait.until(lambda d:d.execute_script("return document.querySelector('#views section section p')?.textContent.includes(arguments[0])",f'frame {seq} · pose'))
        button('Pose '+str(1+truth[i]['owners'].index(1))).click()
    try:
        b.find_element('css selector','#phrases summary').click()
        send(0);select(0);button('Follow selected pose in live view').click()
        click('begin-original')
        for _ in range(4):send(0)
        click('end-interval')
        while not b.find_element('id','begin-original').is_enabled():send(0)
        click('begin-retry')
        for i in range(1,22):send(i)
        lost=b.find_element('css selector','#views > section > p:last-child').text
        assert 'Track lost' in lost,lost
        selected_frame=seq
        select(21)
        resume=b.find_element('xpath','//button[starts-with(text(),"Confirm same dancer as frame")]')
        last_label=resume.text
        assert 'Last matched pose before loss' in b.find_element('css selector','#views section section figcaption').text
        send(22)
        resume.click()
        resumed=b.find_element('css selector','#views > section > p:last-child').text
        assert 'Reviewer resumed the dancer from frame 1 at frame '+str(selected_frame) in resumed,resumed
        for i in range(23,30):send(i)
        click('end-interval')
        wait.until(lambda d:d.find_element('id','begin-original').is_enabled())
        note=b.find_element('id','interval-note').text
        result=b.find_element('id','interval-result').text
        import re
        found=re.search(r'associated in (\d+)/(\d+)',note)
        assert found and 0<int(found[1])<int(found[2]),note
        click('play-retry')
        wait.until(lambda d:f'frame {seq} ·' in d.find_element('id','interval-caption').text)
        assert 'selected pose overlay' in b.find_element('id','interval-caption').text
        form=b.find_element('id','phrase-chat')
        form.find_element('tag name','textarea').send_keys('At which frame and pose did the reviewer confirm the dancer after the loss during the retry?')
        form.find_element('tag name','button').click()
        answer=wait.until(lambda d:d.find_element('css selector','#phrase-answers article p')).text
        assert str(selected_frame) in answer,answer
        evidence=dict(fixture='Two composited performers crossing, scripted reviewer uses jacks source ownership to select the pose',
                      last_match_button=last_label,loss=lost,resumed=resumed,coverage=note,comparison=result,answer=answer)
        (folder/'reviewed-resumption-browser.json').write_text(json.dumps(evidence,indent=2)+'\n')
    finally:click('close')
