"""Inspect the evidence-linked left raise on both proportioned builds."""
import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

folder=Path(__file__).resolve().parent
catalog=json.loads((folder.parents[1]/'site/6/events.json').read_text())
event=next(e for e in catalog['events'] if e['id']=='overhead-arm-path-right-control')
opts=webdriver.ChromeOptions()
opts.add_argument('--headless=new')
opts.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=opts) as b:
    b.get('https://arpa.net.ai/dancecoach/6/')
    question='For the shoulder elbow wrist path right-hand control, how many frames had the right wrist above the head, and how often did the connected model falsely call the left wrist overhead? Show me that replay.'
    b.find_element('id','question').send_keys(question)
    b.find_element('css selector','form button').click()
    wait=WebDriverWait(b,45)
    article=wait.until(lambda d:d.find_element('css selector','#history article'))
    href=f"overhead-arm-path-right-control.mp4#t={event['start_s']:g},{event['end_s']:g}"
    article.find_element('css selector',f'a[href="{href}"]').click()
    video=article.find_element('tag name','video')
    wait.until(lambda d:d.execute_script('return arguments[0].readyState>=2',video))
    position=b.execute_script('return arguments[0].currentTime',video)
    assert abs(position-event['start_s'])<.03
    answer=article.find_element('tag name','p').text
    result=event['models']['chain-connected']
    assert str(event['right_wrist_above_head_frames']) in answer and (str(result['false_left_overhead_frames']) in answer or (result['false_left_overhead_frames']==0 and 'zero' in answer.lower())) and all(w not in answer.lower() for w in ('not provided','unavailable','no replay')), answer
    (folder/'overhead-arm-path-right-control-browser.json').write_text(json.dumps(dict(question=question,answer=answer,href=href,seek_s=position),indent=2)+'\n')
