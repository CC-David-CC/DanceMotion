"""Distinguish the viewed frame at submission from a later citation and a later selection."""
import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

opts=webdriver.ChromeOptions()
opts.add_argument('--headless=new')
opts.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=opts) as b:
    b.get('https://arpa.net.ai/dancecoach/7/held-box/')
    el=lambda name:b.find_element('id',name)
    wait=WebDriverWait(b,60)
    wait.until(lambda _:el('next').is_enabled())
    el('next').click()
    el('next').click()
    assert el('number').text=='58'
    def ask(question):
        el('question').send_keys(question)
        b.find_element('css selector','form button').click()
    def turn(n):
        wait.until(lambda _:len(b.find_elements('css selector','#history article'))==n)
        return b.find_elements('css selector','#history article')[-1]
    ask('Which frame first matched the other dancer?')
    el('next').click()
    first=turn(1)
    anchor=first.find_element('css selector','button')
    assert anchor.text=='Viewed when asked · frame 58'
    citation=next(x for x in first.find_elements('tag name','button') if x.text.startswith('Inspect frame 60'))
    citation.click()
    assert el('number').text=='60'
    b.refresh()
    first=turn(1)
    first.find_element('css selector','button').click()
    assert el('number').text=='58'
    for _ in range(3):el('next').click()
    ask('Which frame was I viewing when I asked my previous question, and whose torso matched on the frame I was viewing then?')
    second=turn(2)
    answer=second.find_element('tag name','p').text
    print(answer,flush=True)
    assert '58' in answer and 'dancer 1' in answer.lower()
    assert second.find_element('css selector','button').text=='Viewed when asked · frame 61'
    citation=next(x for x in second.find_elements('tag name','button') if x.text.startswith('Inspect frame 58'))
    citation.click()
    assert el('number').text=='58'
    Path(__file__).with_name('viewed-frame-chat.json').write_text(json.dumps(dict(
        first_viewed=58,first_cited=60,reloaded=True,followup_viewed=61,answer=answer,followup_cited=58),indent=2)+'\n')
