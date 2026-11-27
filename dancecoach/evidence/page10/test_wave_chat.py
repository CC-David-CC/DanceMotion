"""Verify measured-action dialogue, clip-scoped memory and evidence seeking on the deployed page."""
import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import Select,WebDriverWait

o=webdriver.ChromeOptions()
o.add_argument('--headless=new')
o.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=o) as b:
    b.get('https://arpa.net.ai/dancecoach/10/wave-check/')
    wait=WebDriverWait(b,60)
    def ask(question):
        n=len(b.find_elements('css selector','#answers article'))
        b.find_element('tag name','textarea').send_keys(question)
        b.find_element('css selector','#chat button').click()
        def replied(driver):
            articles=driver.find_elements('css selector','#answers article')
            if len(articles)>n:return articles[-1]
            msg=driver.find_element('id','chat-status').text
            if 'retry' in msg.lower():raise RuntimeError(msg)
        article=wait.until(replied)
        return article,article.find_element('tag name','p').text
    def links(article):
        return [x.text for x in article.find_elements('tag name','button')]
    a,count=ask('How many complete waves did you count?')
    assert len(links(a))==2 and any(s in count.lower() for s in ['two','2']),count
    a,second=ask('Show me the second one.')
    assert links(a)==['Wave 2 · 1.48–1.98 s'],(second,links(a))
    a.find_element('tag name','button').click()
    wait.until(lambda d:d.execute_script('return !video.seeking && video.paused && Math.abs(video.currentTime-1.98)<0.01'))
    a,speed=ask('Was my second wave quicker than my first? How much quicker?')
    assert 'Their measured spans were equal' in speed and 'Hand speed and full movement duration are unknown' in speed,speed
    assert links(a)==['Wave 1 · 0.50–1.00 s','Wave 2 · 1.48–1.98 s'],links(a)
    a,technique=ask('Did my wrist technique meet professional ballet standards?')
    assert any(x in technique.lower() for x in ('unknown','cannot',"can't",'no rubric','not ','unavailable','unable')),technique
    question='When was the second wave relative to count two?'
    a,unmarked=ask(question)
    assert 'no timestamp' in unmarked and links(a)==['Wave 2 · 1.48–1.98 s'],(unmarked,links(a))
    b.execute_script('video.pause();video.currentTime=1')
    wait.until(lambda d:d.execute_script('return !video.seeking && video.currentTime===1'))
    b.find_element('id','mark-cue').click()
    a,anchored=ask(question)
    assert '0.48 s after and 0.98 s after' in anchored and links(a)==['Wave 2 · 1.48–1.98 s'],(anchored,links(a))
    swap=Select(b.find_element('id','clip'))
    swap.select_by_value('raise')
    assert not b.find_elements('css selector','#answers article')
    assert 'unmarked' in b.find_element('id','cue-status').text
    a,raise_answer=ask('Did this contain a complete wave? What evidence is there?')
    assert links(a)==['Unpaired sweep · 3.68 s'] and any(s in raise_answer.lower() for s in ('no ','not ','zero','0')),raise_answer
    a,missing=ask('Show me the second wave.')
    assert all('Wave 2' not in text for text in links(a)) and any(x in missing.lower() for x in ('no ','not ','zero','0','unknown')),missing
    swap.select_by_value('wave')
    assert len(b.find_elements('css selector','#answers article'))==6
    b.refresh()
    wait.until(lambda d:len(d.find_elements('css selector','#answers article'))==6)
    assert '1.00 s' in b.find_element('id','cue-status').text
    b.find_element('id','clear-cue').click()
    a,cleared=ask(question)
    assert 'no timestamp' in cleared,cleared
    report=dict(unmarked=unmarked,anchored=anchored,cleared=cleared,count=count,followup=second,interval_s=[1.48,1.98],paused_at_end=True,raise_answer=raise_answer,speed=speed,technique=technique,missing=missing,restored_after_reload=True)
    Path(__file__).with_name('wave-chat-browser.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)
