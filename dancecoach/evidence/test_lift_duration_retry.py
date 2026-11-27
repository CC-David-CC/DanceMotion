"""Verify the deployed coach remembers the specific hold-duration request and opens both trials."""
import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

folder=Path(__file__).resolve().parent
events={e['attempt']:e for e in json.loads((folder.parent/'site/6/events.json').read_text())['events']
        if e['id'].startswith('left-lift-duration-')}
options=webdriver.ChromeOptions()
options.add_argument('--headless=new')
options.add_argument('--no-sandbox')
turns=[]
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as browser:
    browser.get('https://arpa.net.ai/dancecoach/6/')
    wait=WebDriverWait(browser,60)
    for question,expected in [
        ('In the left-foot stance coached duration retry session, what change was requested after the original right-foot lift? Show the original.',('original',)),
        ('Did the retry achieve that change? Compare the measured durations and show both intervals.',('original','retry'))]:
        browser.find_element('id','question').send_keys(question)
        browser.find_element('css selector','form button').click()
        article=wait.until(lambda b:(a[-1] if len(a:=b.find_elements('css selector','#history article'))>len(turns) else False))
        answer=article.find_element('tag name','p').text
        print(answer,flush=True)
        seeks={}
        for key in expected:
            event=events[key]
            article.find_element('css selector',f'a[href^="{event["video"]}#t="]').click()
            video=article.find_element('tag name','video')
            wait.until(lambda b:b.execute_script('return arguments[0].readyState>=2 && !arguments[0].seeking && Math.abs(arguments[0].currentTime-arguments[1])<.05',video,event['start_s']))
            seeks[key]=video.get_property('currentTime')
        if len(expected)==2:
            assert all(str(events[key]['duration_s']) in answer for key in expected)
        else:
            assert '2' in answer or 'two' in answer.lower()
        turns.append(dict(question=question,answer=answer,seek_s=seeks))
(folder/'page6/lift-duration-retry-browser.json').write_text(json.dumps(turns,indent=2)+'\n')
