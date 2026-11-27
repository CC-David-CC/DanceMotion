"""Correct a camera reading, reload, supersede it, and inspect the live coach's evidence."""
import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait, Select

options=webdriver.ChromeOptions()
options.add_argument('--headless=new')
options.add_argument('--no-sandbox')
key='dancecoach.duet-2107.timing.v1'
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as b:
    b.set_window_size(420,850)
    b.get('https://arpa.net.ai/dancecoach/7/crossing/#duet')
    wait=WebDriverWait(b,60)
    def review(value):
        b.find_element('css selector','#duet-review summary').click()
        video=b.find_element('css selector','#duet video')
        b.execute_script('arguments[0].currentTime=0.8',video)
        wait.until(lambda _:b.execute_script('return !arguments[0].seeking && arguments[0].readyState>=2',video))
        for k,v in [('subject','green'),('camera','diagonal'),('reading',value)]:
            Select(b.find_element('css selector',f'#duet-review select[name="{k}"]')).select_by_visible_text(v)
        b.find_element('css selector','#duet-review button').click()
    def ask(question,n):
        b.find_element('css selector','#duet-chat input').send_keys(question)
        b.find_element('css selector','#duet-chat button').click()
        wait.until(lambda _:len(b.find_elements('css selector','#duet-answers article'))==n)
        return b.execute_script('return JSON.parse(sessionStorage.getItem(arguments[0])).at(-1)',key)
    review('above shoulder')
    b.refresh()
    first=ask('What did I see for green in the diagonal view at 0.8 s, and how does that compare with the camera estimate?',1)
    print(first['answer'],flush=True)
    assert {'review-1','sample-1'}=={e['id'] for e in first['events']}
    sample=next(e for e in first['events'] if e['producer']=='ViTPose exact frame')
    assert sample['time_s']==.8 and f"{abs(sample['height_arm_lengths']):.3f}" in first['answer']
    btn=next(i for i in b.find_elements('css selector','#duet-answers button') if i.text.startswith('Visitor'))
    btn.click()
    wait.until(lambda _:b.execute_script("const v=document.querySelector('#duet video');return !v.seeking && Math.abs(v.currentTime-.8)<.01"))
    review('uncertain')
    b.refresh()
    revised=ask('Can you still confirm what I saw in that frame after my correction?',2)
    print(revised['answer'],flush=True)
    ids={e['id'] for e in revised['events']}
    assert 'review-2' in ids and 'review-1' not in ids and 'uncertain' in revised['answer'].lower()
    log=b.execute_script('return JSON.parse(sessionStorage.getItem(arguments[0]+".reviews"))',key)
    assert log[-1]['supersedes']==1 and log[0]['tick']==8
    Path(__file__).with_name('review-browser.json').write_text(json.dumps(dict(reviews=log,first=first,revised=revised),indent=2))
