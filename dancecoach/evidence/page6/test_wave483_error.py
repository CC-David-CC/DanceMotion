"""Resolve a dancer and a controller follow-up through the public lab coach."""
from pathlib import Path
import json
import re

from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

options=webdriver.ChromeOptions()
options.add_argument('--headless=new')
options.add_argument('--no-sandbox')
turns=[]
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as browser:
    browser.get('https://arpa.net.ai/dancecoach/6/')
    wait=WebDriverWait(browser,100)
    for question,setting,time,error in [
        ('On wave 483, where was the taller dancer’s baseline right wrist farthest from its target? Give the maximum in arm lengths and show me the frame.','baseline',0.54,0.6303),
        ('For her, what was the maximum with one-eighth feedback? Show me that frame.','one-eighth',0.52,0.5888),
        ('At that instant for her with one-eighth feedback, was the largest miss sideways, vertical, or in depth? Was the simulated wrist higher or lower than its target, and by how many arm lengths vertically?', 'one-eighth',0.52,0.5368),
        ('Did her wrist ever catch up to the raised target height using that controller? Show the first frame where it did. Give both the movie and simulation times. Was there still a 3D position error?', 'one-eighth',0.84,0.2141)]:
        browser.find_element('id','question').send_keys(question)
        browser.find_element('css selector','form button').click()
        wait.until(lambda _:len(browser.find_elements('css selector','#history article'))>len(turns))
        article=browser.find_elements('css selector','#history article')[-1]
        answer=article.find_element('tag name','p').text
        print(answer,flush=True)
        values=[float(v) for v in re.findall(r'\d+\.\d+',answer)]
        assert any(abs(v-error)<0.005 for v in values),answer
        if len(turns)==2:
            assert ('vertical' in answer.lower() or 'height' in answer.lower()) and any(
                word in answer.lower() for word in ('lower','below','under')),answer
        if len(turns)==3:
            assert '0.84' in answer and '0.86' in answer,answer
        link=next(a for a in article.find_elements('tag name','a') if 'taller' in a.text and setting in a.text and ('catches' in a.text)==(len(turns)==3))
        link.click()
        video=article.find_element('tag name','video')
        wait.until(lambda _:browser.execute_script('return arguments[0].readyState>=2 && !arguments[0].seeking',video))
        actual=video.get_property('currentTime')
        assert abs(actual-time)<.01,actual
        turns.append(dict(question=question,answer=answer,citation=link.get_attribute('href'),seek_s=actual))
Path(__file__).with_name('wave483-error-chat.json').write_text(json.dumps(turns,indent=2)+'\n')
