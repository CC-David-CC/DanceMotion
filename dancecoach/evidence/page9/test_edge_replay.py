"""Inspect a missed source panel, then both detections on the deployed replay."""
import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

opt=webdriver.ChromeOptions()
opt.add_argument('--headless=new')
opt.add_argument('--no-sandbox')
rows=[]
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=opt) as b:
    b.get('https://arpa.net.ai/dancecoach/9/#edges')
    wait=WebDriverWait(b,30)
    wait.until(lambda d:d.execute_script('return document.querySelector("video").readyState>=2'))
    for i,(t,question,expected) in enumerate([(1.01,'Which performer was detected at this time?',['right']),
                                             (1.11,'And which performers did it detect now?',['left','right'])],1):
        b.execute_script('document.querySelector("video").currentTime=arguments[0]',t)
        wait.until(lambda d:d.execute_script('return !document.querySelector("video").seeking'))
        b.find_element('tag name','textarea').send_keys(question)
        b.find_element('css selector','form button').click()
        article=wait.until(lambda d:d.find_element('css selector',f'#dialog article:nth-child({i})'))
        answer=article.find_element('tag name','p').text.lower()
        assert all(term in answer for term in expected),answer
        cite=next(k for k in article.find_elements('tag name','button') if k.text==f'See {round(t,1):.2f} s')
        cite.click()
        seek=b.execute_script('return document.querySelector("video").currentTime')
        assert abs(seek-round(t,1))<.01
        rows.append(dict(question=question,time=t,answer=answer,cited_s=seek))
Path(__file__).with_name('edge-replay-browser.json').write_text(json.dumps(rows,indent=2)+'\n')
print(rows)
