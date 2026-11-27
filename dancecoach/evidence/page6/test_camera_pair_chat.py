"""Ask about a falsely accepted wrist, follow up, and open both cited views."""
import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

options=webdriver.ChromeOptions()
options.add_argument('--headless=new')
options.add_argument('--no-sandbox')
turns=[]
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as browser:
    browser.get('https://arpa.net.ai/dancecoach/6/')
    wait=WebDriverWait(browser,120)
    for question,method in [
            ('On wave 482 with the low and high cameras, show the sample where ViTPose reported the wrist outside the 5 cm tolerance. How far off was it?', 'raw'),
            ('What did the patch refiner report at that same sample? Show me.', 'refined')]:
        browser.find_element('id','question').send_keys(question)
        browser.find_element('css selector','form button').click()
        wait.until(lambda b:len(b.find_elements('css selector','#history article'))>len(turns))
        article=browser.find_elements('css selector','#history article')[-1]
        answer=article.find_element('tag name','p').text
        print(answer,flush=True)
        link=article.find_element('css selector',f'a[href*="model={method}"]')
        href=link.get_attribute('href')
        link.click()
        wait.until(lambda b:b.find_element('id','decision').text.startswith(('Reported wrist','Wrist position withheld')))
        decision=browser.find_element('id','decision').text
        assert browser.find_element('id','sample').get_property('value')=='7'
        assert browser.find_element('id','model').get_property('value')==method
        assert browser.find_element('id','pair').get_property('value')=='low-high/front|low-high/orbit'
        if method=='raw':
            assert '7.7' in answer and 'outside tolerance' in decision
        else:
            assert any(w in answer.lower() for w in ('withheld','did not report','no position','no wrist','not report')) and 'withheld' in decision
        turns.append(dict(question=question,answer=answer,citation=href,viewer=decision))
        browser.back()
        wait.until(lambda b:b.find_elements('css selector','#history article'))
Path(__file__).with_name('wave482-camera-pair-chat.json').write_text(json.dumps(turns,indent=2)+'\n')
