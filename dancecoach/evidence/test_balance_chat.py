"""Ask about a measured hold, follow up about landing, and verify both deployed replay seeks."""
import json
import sys
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

options=webdriver.ChromeOptions()
options.add_argument('--headless=new')
options.add_argument('--no-sandbox')
path=Path(__file__).resolve().parent
record=json.loads((path.parent/'site/6/events.json').read_text())
events={e['id']:e for e in record['events']}
turns=[]
recovered='--recovered' in sys.argv
questions=[('In the successful early-return simulation, how long did the reference-size dancer balance on the left foot? Show me.',
            'early-left-hold'),('What happened afterward when that dancer put the raised foot down? Show me the landing.',
                                'early-left-landing')] if recovered else [
    ('In the earlier trial that fell, how long did the reference-size dancer hold the one-foot balance on the left foot? Show me both views.',
     'balance-left-upright'),('What happened after that when the lifted foot came down? Show me.', 'balance-left-landing')]
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as b:
    b.get('https://arpa.net.ai/dancecoach/6/')
    wait=WebDriverWait(b,90)
    for question,event_id in questions:
        event=events[event_id]
        b.find_element('id','question').send_keys(question)
        b.find_element('css selector','form button').click()
        article=wait.until(lambda b: (a[-1] if len(a:=b.find_elements('css selector','#history article'))>len(turns) else False))
        answer=article.find_element('css selector','p').text
        link=article.find_element('css selector',f'a[href^="{event["video"]}#t={event["start_s"]:g},"]')
        link.click()
        video=article.find_element('tag name','video')
        wait.until(lambda b:b.execute_script('return arguments[0].readyState>=2 && !arguments[0].seeking && Math.abs(arguments[0].currentTime-arguments[1])<.05',video,event['start_s']))
        seek=video.get_property('currentTime')
        assert abs(seek-event['start_s'])<.05
        if event_id=='early-left-hold':
            assert '3.88' in answer
        elif event_id=='early-left-landing':
            assert any(w in answer.lower() for w in ('upright','recover','stable','both'))
        elif event_id.endswith('upright'):
            assert '3.36' in answer
        else:
            assert any(w in answer.lower() for w in ('tip','fell','fall','failed','lost'))
        turns.append(dict(question=question,answer=answer,video=event['video'],seek_s=seek))
(path/'page6'/('recovered-balance-chat-browser.json' if recovered else 'balance-chat-browser.json')).write_text(json.dumps(turns,indent=2)+'\n')
