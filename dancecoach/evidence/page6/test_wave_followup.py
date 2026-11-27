"""Verify deployed wave conversation, source clip and seek time for a follow-up."""
import json
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

options=webdriver.ChromeOptions()
options.add_argument('--headless=new')
options.add_argument('--no-sandbox')
rows=[]
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as browser:
    wait=WebDriverWait(browser,45)
    for name,end in [('short',2.04),('long',2.10)]:
        browser.get('https://arpa.net.ai/dancecoach/6/')
        browser.execute_script('sessionStorage.clear()')
        browser.refresh()
        for n,q in enumerate([f'How many complete waves were measured in the {name} right-hand recording?',
                               'Show me the second one.'],1):
            browser.find_element('id','question').send_keys(q)
            browser.find_element('css selector','form button').click()
            wait.until(lambda b:len(b.find_elements('css selector','#history article'))==n)
        article=browser.find_elements('css selector','#history article')[-1]
        start=1.0 if name=='short' else 1.14
        href=f'{name}-wave-50hz.mp4#t={start:g},{end:g}'
        link=article.find_element('css selector',f'a[href="{href}"]')
        answer=article.find_element('tag name','p').text
        link.click()
        wait.until(lambda b:b.execute_script('return document.querySelector("video")?.readyState>=2'))
        position=browser.execute_script('const v=document.querySelector("video");v.pause();return v.currentTime;')
        assert start-.05<=position<=end+.05,(href,position)
        rows.append(dict(recording=name,question=q,answer=answer,href=href,observed_player_s=position))
Path(__file__).with_name('wave-followup-browser.json').write_text(json.dumps(rows,indent=2)+'\n')
