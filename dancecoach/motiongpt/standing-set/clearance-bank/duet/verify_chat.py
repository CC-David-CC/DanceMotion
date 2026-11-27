"""Exercise timing questions, reload, evidence seeking, and the missing diagonal reading."""
import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait
options=webdriver.ChromeOptions()
options.add_argument('--headless=new')
options.add_argument('--no-sandbox')
key='dancecoach.duet-2107.timing.v1'
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as browser:
    wait=WebDriverWait(browser,55)
    browser.set_window_size(420,850)
    browser.get('https://arpa.net.ai/dancecoach/7/crossing/#duet')
    turns=[]
    for question,needed in [
        ('Which dancer first showed a raised right wrist in front view and how far apart were the first observations?',{'front-red','front-green'}),
        ('Did the diagonal camera also see the second dancer clear shoulder level?',{'diagonal-green'}),
        ('Can we establish when the green dancer actually began moving?',set())]:
        field=browser.find_element('css selector','#duet-chat input')
        field.send_keys(question)
        browser.find_element('css selector','#duet-chat button').click()
        wait.until(lambda _:len(browser.find_elements('css selector','#duet-answers article'))==len(turns)+1)
        turn=browser.execute_script('return JSON.parse(sessionStorage.getItem(arguments[0])).at(-1)',key)
        print(turn['answer'],flush=True)
        assert needed<={e['id'] for e in turn['events']},turn
        for btn in browser.find_elements('css selector','#duet-answers article:last-child button'):
            target=float(btn.text.split()[-2])
            btn.click()
            wait.until(lambda _:browser.execute_script("const v=document.querySelector('#duet video');return !v.seeking && Math.abs(v.currentTime-arguments[0])<0.01",target))
        turns.append(turn)
        if len(turns)==1:
            assert '0.7' in turn['answer'] and 'red' in turn['answer'].lower()
            browser.refresh()
    Path(__file__).with_name('chat-browser.json').write_text(json.dumps(turns,indent=2))
