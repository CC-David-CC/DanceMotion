"""Ask for the second wave of the longer-thigh build and inspect its two-view replay."""
import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

folder=Path(__file__).resolve().parent
catalog=json.loads((folder.parents[1]/'site/6/events.json').read_text())
event=next(e for e in catalog['events'] if e['id']=='wave-proportions-0.9')
opts=webdriver.ChromeOptions()
opts.add_argument('--headless=new')
opts.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=opts) as b:
    b.get('https://arpa.net.ai/dancecoach/6/')
    question='Show me the second wave on the longer-thigh dancer in the damping trial. How closely did its right wrist follow the target?'
    b.find_element('id','question').send_keys(question)
    b.find_element('css selector','form button').click()
    wait=WebDriverWait(b,45)
    article=wait.until(lambda d:d.find_element('css selector','#history article'))
    href=f"proportioned-wave.mp4#t={event['start_s']:g},{event['end_s']:g}"
    article.find_element('css selector',f'a[href="{href}"]').click()
    video=article.find_element('tag name','video')
    wait.until(lambda d:d.execute_script('return arguments[0].readyState>=2',video))
    position=b.execute_script('return arguments[0].currentTime',video)
    assert abs(position-event['start_s'])<.03
    answer=article.find_element('tag name','p').text
    (folder/'proportioned-wave-browser.json').write_text(json.dumps(dict(question=question,answer=answer,href=href,seek_s=position),indent=2)+'\n')
