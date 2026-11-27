"""Exercise a measured hold, follow-up subject switch and frame-linked replay."""
from pathlib import Path
import json
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

opts = webdriver.ChromeOptions()
opts.add_argument('--headless=new')
opts.add_argument('--no-sandbox')
rows = []
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=opts) as browser:
    browser.set_window_size(390,860)
    browser.get('https://arpa.net.ai/dancecoach/6/heel-rise/')
    browser.find_element('partial link text','Ask the coach').click()
    wait = WebDriverWait(browser,120)
    for scale, height, load in [('0.9','10.6','259'),('1.1','12.7','426')]:
        field = browser.find_element('id','question')
        if rows:
            field.clear()
            field.send_keys('And for the taller dancer at that same instant? Give both measurements per foot.')
        else:
            assert 'heel rise' in field.get_attribute('value')
        browser.find_element('css selector','form button').click()
        wait.until(lambda b: len(b.find_elements('css selector','#history article')) == len(rows)+1)
        article = browser.find_elements('css selector','#history article')[-1]
        answer = article.find_element('tag name','p').text
        assert height in answer and load in answer, answer
        link = article.find_element('css selector',f'a[href*="scale={scale}&frame=75"]')
        href = link.get_attribute('href')
        link.click()
        section = browser.find_element('css selector',f'section[data-scale="{scale}"]')
        wait.until(lambda b:'3.02 s' in section.find_element('class name','measure').text)
        rows.append(dict(scale=scale,answer=answer,citation=href,display=section.find_element('class name','measure').text))
        browser.back()
Path(__file__).with_name('powered-heel-chat.json').write_text(json.dumps(rows,indent=2)+'\n')
print(rows)
