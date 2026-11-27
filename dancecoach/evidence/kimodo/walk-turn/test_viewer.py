"""Exercise deployed lab retrieval, endpoint navigation and synchronized camera overlays."""
import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import Select,WebDriverWait

opts=webdriver.ChromeOptions()
opts.add_argument('--headless=new')
opts.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=opts) as b:
    b.get('https://arpa.net.ai/dancecoach/6/')
    wait=WebDriverWait(b,60)
    q='In the packaged Kimodo walk and right-turn example, compare the net travel headings of the two prompt intervals.'
    b.find_element('id','question').send_keys(q)
    b.find_element('css selector','form button').click()
    article=wait.until(lambda d:d.find_element('css selector','#history article'))
    answer=article.find_element('tag name','p').text
    assert '25.17' in answer and '1.19' in answer,answer
    links=article.find_elements('css selector','a')
    assert {a.get_attribute('href').split('#')[-1] for a in links}=={'frame=106','frame=226'}
    links[-1].click()
    frames=[]
    wait.until(lambda d:len(d.find_elements('css selector','#time option'))==6)
    for option in Select(b.find_element('id','time')).options:
        frame=option.get_attribute('value')
        Select(b.find_element('id','time')).select_by_value(frame)
        wait.until(lambda d:d.find_element('id','status').text.startswith('Frame '+frame+' ·'))
        wait.until(lambda d:d.execute_script("const v=document.querySelector('video');return v.readyState>=2 && !v.seeking && Math.abs(v.currentTime-arguments[0])<.025",int(frame)/30))
        assert len(b.find_elements('css selector','canvas'))==5
        frames.append(int(frame))
    original=b.execute_script("return document.querySelector('canvas').toDataURL()")
    b.find_element('id','overlay').click()
    wait.until(lambda d:d.execute_script("return document.querySelector('canvas').toDataURL()")!=original)
    assert len(frames)==6
    Path(__file__).with_name('viewer-browser.json').write_text(json.dumps(dict(question=q,answer=answer,
        visited_frames=frames,views_each=5,continuous_replay_seek_checked=True,overlay_changed_pixels=True),indent=2)+'\n')
