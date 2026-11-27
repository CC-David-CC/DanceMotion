"""Check the deployed actuated trial, first contact seek, and evidence-linked lab answer."""
import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

opts=webdriver.ChromeOptions()
opts.add_argument('--headless=new')
opts.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=opts) as b:
    b.get('https://arpa.net.ai/dancecoach/6/walk-turn/')
    wait=WebDriverWait(b,60)
    b.find_element('id','impact').click()
    def paused_at_impact(selector):
        return b.execute_script("const v=document.querySelector(arguments[0]);return v?.readyState>=2 && v.paused && !v.seeking && Math.abs(v.currentTime-.78)<.01",selector)
    wait.until(lambda d:paused_at_impact('#actuated'))
    b.get('https://arpa.net.ai/dancecoach/6/')
    q='In the actuated walk-and-turn stance-drive trial, when was the first sampled nonsole floor contact and which surfaces carried it?'
    b.find_element('id','question').send_keys(q)
    b.find_element('css selector','form button').click()
    turn=wait.until(lambda d:d.find_element('css selector','#history article'))
    answer=turn.find_element('tag name','p').text
    assert ('0.8' in answer and 'palm' in answer and ('knee' in answer or 'lower leg' in answer)),answer
    turn.find_element('css selector','a[href="walk-turn/actuated.mp4#t=0.78,0.8"]').click()
    wait.until(lambda d:paused_at_impact('#history video'))
    Path(__file__).with_name('actuated-browser.json').write_text(json.dumps(dict(question=q,answer=answer,
        source_clock_s=.8,observed_player_s=b.execute_script("return document.querySelector('#history video').currentTime")),indent=2)+'\n')
