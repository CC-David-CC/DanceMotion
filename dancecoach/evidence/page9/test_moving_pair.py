"""Check the two-person replay, deployed model answers and cited frame seeks."""
from pathlib import Path
import json
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

options=webdriver.ChromeOptions()
for arg in ['--headless=new','--no-sandbox','--window-size=420,860']:
    options.add_argument(arg)
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as b:
    b.get('https://arpa.net.ai/dancecoach/9/#pair')
    wait=WebDriverWait(b,20)
    video=b.find_element('tag name','video')
    assert b.find_element('id','pair-credit').is_displayed()
    wait.until(lambda d:d.execute_script('return arguments[0].readyState>=2',video))
    answers=[]
    for t,count in [(1.61,2),(1.71,1)]:
        b.execute_script('arguments[0].currentTime=arguments[1]',video,t)
        wait.until(lambda d:d.execute_script('return !arguments[0].seeking',video))
        b.find_element('tag name','textarea').send_keys('How many poses did the detector find in the latest sample? Cite that sample.')
        b.find_element('css selector','form button').click()
        article=wait.until(lambda d:(rows[-1] if len(rows:=d.find_elements('tag name','article'))>len(answers) else None))
        answer=article.find_element('tag name','p').text
        assert any(term in answer.lower() for term in (str(count),['one','two'][count-1])),answer
        link=next(btn for btn in article.find_elements('tag name','button') if f'{t-.01:.2f} s' in btn.text)
        link.click()
        wait.until(lambda d:abs(d.execute_script('return arguments[0].currentTime',video)-(t-.01))<.002)
        answers.append(dict(answer=answer,citation=link.text))
    b.find_element('tag name','textarea').send_keys('At 1.70 seconds how many poses did the separate crop search detect, compared with the full-frame detector?')
    b.find_element('css selector','form button').click()
    article=wait.until(lambda d:(rows[-1] if len(rows:=d.find_elements('tag name','article'))==3 else None))
    answer=article.find_element('tag name','p').text
    assert ('two' in answer.lower() or '2' in answer) and ('one' in answer.lower() or '1 pose' in answer),answer
    link=next(btn for btn in article.find_elements('tag name','button') if '1.70 s' in btn.text)
    answers.append(dict(crop_comparison=answer,citation=link.text))
Path(__file__).with_name('moving-pair-browser.json').write_text(json.dumps(answers,indent=2)+'\n')
