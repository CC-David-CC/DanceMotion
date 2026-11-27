"""Exercise free-form lab retrieval, follow-up context, reload and evidence seek."""
import argparse
import json
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--wave',action='store_true')
wave=parser.parse_args().wave
filename='two-size-wave-tracking.mp4' if wave else 'two-size-reach-refined.mp4'
options=webdriver.ChromeOptions()
options.add_argument('--headless=new')
options.add_argument('--no-sandbox')
rows=[]
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as browser:
    browser.get('https://arpa.net.ai/dancecoach/6/')
    wait=WebDriverWait(browser,60)
    questions=[
            ('In the refined two-size arm extension replay, how many estimates were available for each build?', '0,7'),
            ('After initialization, show the first time both builds withheld a reach estimate. Why?', '1.4,1.6'),
            ('At the next sample, which build recovered and what was its estimated reach?', '1.6,1.8')]
    if wave:
        questions=[
            ('In the nine-second two-size wave tracking replay, how many reach estimates were available for each dancer?', '0,9'),
            ('After initialization, when did the smaller dancer first lose its estimate, and what happened to the reconstructed forearm length?', '1.2,1.4'),
            ('Show the next sample. What reach did the model recover for that dancer?', '1.4,4.2')]
    for question,fragment in questions:
        browser.find_element('id','question').send_keys(question)
        browser.find_element('css selector','form button').click()
        wait.until(lambda d:len(d.find_elements('css selector','#history article'))==len(rows)+1)
        article=browser.find_elements('css selector','#history article')[-1]
        answer=article.find_element('tag name','p').text
        links=[a.get_attribute('href') for a in article.find_elements('tag name','a')]
        print(question,answer,links,flush=True)
        link=article.find_element('css selector',f'a[href="{filename}#t={fragment}"]')
        if not rows:
            assert all(n in answer for n in (('31','36') if wave else ('21','23')))
        elif len(rows)==1:
            assert any(s in answer.lower() for s in ('length','median','segment'))
            if wave: assert '36.4' in answer and '1.2' in answer,answer
        else:
            events=json.loads((Path(__file__).resolve().parents[2]/'site/6/events.json').read_text())['events']
            subject='smaller' if wave else 'larger'
            event_id='wave-reach-7' if wave else 'size-reach-8'
            point=next(e for e in events if e['id']==event_id)['first_sample'][subject]['estimated_reach_percent']
            assert subject in answer.lower() and str(point) in answer,answer
        link.click()
        start,end=map(float,fragment.split(','))
        video=article.find_element('tag name','video')
        wait.until(lambda d:d.execute_script("return arguments[0].readyState>=2 && !arguments[0].seeking && Math.abs(arguments[0].currentTime-arguments[1])<0.02",video,start))
        position=browser.execute_script("return arguments[0].currentTime",video)
        rows.append(dict(question=question,answer=answer,source=links,player_time_s=position))
        browser.refresh()
Path(__file__).with_name('wave-reach-followup-browser.json' if wave else 'reach-followup-browser.json').write_text(json.dumps(rows,indent=2)+'\n')
