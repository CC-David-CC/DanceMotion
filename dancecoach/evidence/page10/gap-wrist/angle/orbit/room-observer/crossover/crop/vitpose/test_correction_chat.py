"""Exercise current selection, model follow-up, seekable citations and changed identification."""
import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

options=webdriver.ChromeOptions()
options.add_argument('--headless=new')
options.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as browser:
    browser.set_window_size(400,800)
    browser.get('https://arpa.net.ai/dancecoach/10/wrist-track/correction/')
    wait=WebDriverWait(browser,65)
    el=lambda k:browser.find_element('id',k)
    wait.until(lambda _:el('a').is_enabled())
    el('a').click()
    def ask(question):
        old=len(browser.find_elements('css selector','#answers article'))
        el('question').send_keys(question)
        el('ask').click()
        wait.until(lambda _:len(browser.find_elements('css selector','#answers article'))>old)
        return browser.find_elements('css selector','#answers article')[-1]
    linked=ask('How long did you track the wrist after my selection?')
    assert '0.62' in linked.text and '0.22' in linked.text,linked.text
    gap=ask('When did you first lose it after that selection?')
    assert '0.82' in gap.text,gap.text
    gap.find_elements('tag name','button')[-1].click()
    assert el('status').text.startswith('0.82 s') and 'could not be matched' in el('status').text
    browser.execute_script("let r=document.getElementById('time');r.value=0;r.dispatchEvent(new Event('input'))")
    el('b').click()
    revision=ask('Which candidate did I identify at the start?')
    assert 'candidate b' in revision.text.lower(),revision.text
    browser.refresh()
    wait.until(lambda _:el('a').is_enabled())
    assert len(browser.find_elements('css selector','#answers article'))==3
    turns=browser.execute_script("return JSON.parse(sessionStorage.getItem('dancecoach.wrist-correction.speckled-wave.v1.chat'))")
    Path(__file__).with_name('correction-chat-browser.json').write_text(json.dumps(turns,indent=2)+'\n')
    for t in turns: print(t['answer'])
