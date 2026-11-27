"""Inspect the evidence-linked left raise on both proportioned builds."""
import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

folder=Path(__file__).resolve().parent
catalog=json.loads((folder.parents[1]/'site/6/events.json').read_text())
event=next(e for e in catalog['events'] if e['id']=='proportioned-fresh-bank-raise-left')
opts=webdriver.ChromeOptions()
opts.add_argument('--headless=new')
opts.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=opts) as b:
    b.get('https://arpa.net.ai/dancecoach/6/')
    question='In the second frozen bank on proportioned builds, did the left wrist reach above the head joint on the target and on each of the two simulated builds? Show the overhead check.'
    b.find_element('id','question').send_keys(question)
    b.find_element('css selector','form button').click()
    wait=WebDriverWait(b,45)
    article=wait.until(lambda d:d.find_element('css selector','#history article'))
    href=f"proportioned-fresh-bank.mp4#t={event['start_s']:g},{event['end_s']:g}"
    article.find_element('css selector',f'a[href="{href}"]').click()
    video=article.find_element('tag name','video')
    wait.until(lambda d:d.execute_script('return arguments[0].readyState>=2',video))
    position=b.execute_script('return arguments[0].currentTime',video)
    assert abs(position-event['start_s'])<.03
    answer=article.find_element('tag name','p').text
    assert 'target' in answer.lower() and any(w in answer.lower() for w in ('neither','below','short','only','did not')), answer
    (folder/'proportioned-overhead-browser.json').write_text(json.dumps(dict(question=question,answer=answer,href=href,seek_s=position),indent=2)+'\n')
