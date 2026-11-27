"""Verify the crossing replay answers and seeks to the duplicate detection."""
import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

opts=webdriver.ChromeOptions()
for flag in ('--headless=new','--no-sandbox','--window-size=420,860'):
    opts.add_argument(flag)
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=opts) as b:
    b.get('https://arpa.net.ai/dancecoach/9/#crossing')
    wait=WebDriverWait(b,20)
    video=b.find_element('tag name','video')
    wait.until(lambda d:d.execute_script('return arguments[0].readyState>=2',video))
    assert b.find_element('id','pair-credit').is_displayed()
    b.execute_script('arguments[0].currentTime=1.31',video)
    wait.until(lambda d:d.execute_script('return !arguments[0].seeking',video))
    b.find_element('tag name','textarea').send_keys('Did the two detections at 1.30 seconds identify different people? Whose shoulders were the estimates on?')
    b.find_element('css selector','form button').click()
    article=wait.until(lambda d:d.find_element('css selector','article'))
    answer=article.find_element('tag name','p').text
    assert 'pli' in answer.lower() and any(t in answer.lower() for t in ['same','both']),answer
    btn=next(e for e in article.find_elements('tag name','button') if '1.30 s' in e.text)
    btn.click()
    wait.until(lambda d:abs(d.execute_script('return arguments[0].currentTime',video)-1.3)<.002)
    Path(__file__).with_name('crossing-browser.json').write_text(json.dumps(dict(answer=answer,citation=btn.text),indent=2)+'\n')
