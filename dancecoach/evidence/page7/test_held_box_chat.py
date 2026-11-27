"""Ask about ambiguity and the subsequent switch and follow both public frame citations."""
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
    browser.get('https://arpa.net.ai/dancecoach/7/held-box/')
    wait=WebDriverWait(browser,70)
    for question,frame in [('When did the torso first become ambiguous, and what did the motion check see?',59),
                           ('And when did it first match the other dancer after that? Which dancer?',60)]:
        wait.until(lambda _:browser.find_element('css selector','form button').is_enabled())
        browser.find_element('id','question').send_keys(question)
        browser.find_element('css selector','form button').click()
        wait.until(lambda _:len(browser.find_elements('css selector','#history article'))==len(turns)+1)
        article=browser.find_elements('css selector','#history article')[-1]
        answer=article.find_element('tag name','p').text
        print(answer,flush=True)
        assert str(frame) in answer
        if frame==60:assert 'dancer 2' in answer.lower()
        link=next(b for b in article.find_elements('tag name','button') if b.text.startswith(f'Inspect frame {frame} '))
        link.click()
        assert browser.find_element('id','number').text==str(frame)
        turns.append(dict(question=question,answer=answer,citation=link.text,selected_frame=frame))
    browser.refresh()
    wait.until(lambda _:len(browser.find_elements('css selector','#history article'))==2)
    next(b for b in browser.find_elements('css selector','#history article:last-child button')
         if b.text.startswith('Inspect frame 60 ')).click()
    assert browser.find_element('id','number').text=='60'
Path(__file__).with_name('held-box-chat.json').write_text(json.dumps(turns,indent=2)+'\n')
