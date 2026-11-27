"""Ask for the open-arms damping regression and inspect both controllers."""
import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

folder=Path(__file__).resolve().parent
catalog=json.loads((folder.parents[1]/'site/6/events.json').read_text())
opts=webdriver.ChromeOptions()
opts.add_argument('--headless=new')
opts.add_argument('--no-sandbox')
results=[]
for suffix,skill,question,expected in [('', 'open-arms','Compare damping 450 and 700 during open arms in the five basic skills. Which build lost sole support?', '700'),
    ('-d675-transfer','right-wave','Show the wave in the 675 damping transfer test. Which dancer first lost sole support and when?', '3.36')]:
    event=next(e for e in catalog['events'] if e['id']=='proportioned-basics'+suffix+'-'+skill)
    with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=opts) as b:
        b.get('https://arpa.net.ai/dancecoach/6/')
        b.find_element('id','question').send_keys(question)
        b.find_element('css selector','form button').click()
        wait=WebDriverWait(b,45)
        article=wait.until(lambda d:d.find_element('css selector','#history article'))
        href=f"proportioned-basics{suffix}.mp4#t={event['start_s']:g},{event['end_s']:g}"
        article.find_element('css selector',f'a[href="{href}"]').click()
        video=article.find_element('tag name','video')
        wait.until(lambda d:d.execute_script('return arguments[0].readyState>=2',video))
        position=b.execute_script('return arguments[0].currentTime',video)
        assert abs(position-event['start_s'])<.03
        answer=article.find_element('tag name','p').text
        assert expected in answer and 'thigh' in answer.lower(),answer
        results.append(dict(question=question,answer=answer,href=href,seek_s=position))
(folder/'proportioned-basics-browser.json').write_text(json.dumps(results,indent=2)+'\n')
