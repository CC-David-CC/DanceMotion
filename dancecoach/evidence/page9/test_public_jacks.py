"""Exercise recorded-footage chat and interval playback on a phone-width viewport."""
import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

options=webdriver.ChromeOptions()
for flag in ('--headless=new','--no-sandbox','--window-size=420,860'):
    options.add_argument(flag)
url='https://arpa.net.ai/dancecoach/9/#jacks'
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as b:
    b.get(url)
    wait=WebDriverWait(b,25)
    video=b.find_element('tag name','video')
    wait.until(lambda _:b.execute_script('return arguments[0].readyState>=2',video))
    assert b.find_element('id','credit').is_displayed()
    def seek(t):
        b.execute_script('arguments[0].pause();arguments[0].currentTime=arguments[1]',video,t)
        wait.until(lambda _:b.execute_script('return !arguments[0].seeking',video))
    def ask(q):
        articles=b.find_elements('tag name','article')
        b.find_element('tag name','textarea').send_keys(q)
        b.find_element('css selector','form button').click()
        wait.until(lambda _:len(b.find_elements('tag name','article'))>len(articles))
        return b.find_elements('tag name','article')[-1]
    seek(2.85)
    count=ask('How many left wrist raises have finished?').find_element('tag name','p').text
    assert 'three' in count.lower() or '3' in count,count
    follow=ask('Show me the second one.')
    answer=follow.find_element('tag name','p').text
    link=next(e for e in follow.find_elements('tag name','button') if e.text.startswith('Replay left raise 2'))
    link.click()
    wait.until(lambda _:b.execute_script('return arguments[0].currentTime>1.15 && !arguments[0].paused',video))
    wait.until(lambda _:b.execute_script('return arguments[0].paused',video))
    end=b.execute_script('return arguments[0].currentTime',video)
    assert 1.59<=end<=1.64,end
    seek(1.5)
    early=ask('Has the second left wrist raise finished yet?')
    earlier=early.find_element('tag name','p').text
    assert not any('raise 2' in e.text for e in early.find_elements('tag name','button'))
    assert any(w in earlier.lower() for w in ('not','only one','no,','no evidence','unknown')),earlier
    Path(__file__).with_name('public-jacks-browser.json').write_text(json.dumps(dict(url=url,count=count,
        followup=answer,replay_stopped_s=end,rewind_answer=earlier),indent=2)+'\n')
