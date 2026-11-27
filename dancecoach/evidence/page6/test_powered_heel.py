from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait
import json
from pathlib import Path
opts=webdriver.ChromeOptions()
opts.add_argument('--headless=new')
opts.add_argument('--no-sandbox')
rows=[]
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'), options=opts) as b:
    wait=WebDriverWait(b,20)
    for width in (390,1280):
        b.set_window_size(width,860)
        b.get('https://arpa.net.ai/dancecoach/6/')
        b.find_element('css selector','a[href="heel-rise/"]').click()
        for section in b.find_elements('css selector','section[data-scale]'):
            v=section.find_element('tag name','video')
            wait.until(lambda _: b.execute_script('return arguments[0].readyState>=2',v))
            section.find_element('tag name','button').click()
            msg=section.find_element('css selector','.measure')
            wait.until(lambda _: '3.02 s' in msg.text)
            scale=section.get_attribute('data-scale')
            samples=b.execute_async_script('fetch(arguments[0]+".json").then(r=>r.json()).then(arguments[1])',scale)
            t,l,r,f,g=samples[75]
            assert f'{l:.1f} / {r:.1f} cm' in msg.text
            assert f'{round(f)} / {round(g)} N' in msg.text
            rows.append(dict(width=width,scale=scale,hold=msg.text))
            b.execute_script('arguments[0].play()',v)
            wait.until(lambda _: b.execute_script('return arguments[0].currentTime>3.2',v))
            b.execute_script('arguments[0].pause()',v)
Path('dancecoach/evidence/page6/powered-heel-browser.json').write_text(json.dumps(rows,indent=2)+'\n')
print(rows)
