"""Ask the deployed coach about support and follow the citations for both builds."""
import json
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

options=webdriver.ChromeOptions()
options.add_argument('--headless=new')
options.add_argument('--no-sandbox')
turns=[]
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'), options=options) as browser:
    browser.get('https://arpa.net.ai/dancecoach/6/')
    wait=WebDriverWait(browser,120)
    for question,dancer,time in [
        ('When the smaller dancer opened both arms, did both collision soles clear the floor in the simulation? How many times and by how much?', 'Smaller',25.68),
        ('And the taller dancer in that same trial? Did each foot stay down? Show me her feet.', 'Taller',23.80)]:
        browser.find_element('id','question').send_keys(question)
        browser.find_element('css selector','form button').click()
        wait.until(lambda d:len(d.find_elements('css selector','#history article'))==len(turns)+1)
        article=browser.find_elements('css selector','#history article')[-1]
        answer=article.find_element('tag name','p').text
        print(answer,flush=True)
        link=article.find_element('xpath',f'.//a[starts-with(text(),"{dancer} dancer opening both arms")]')
        link.click()
        video=article.find_element('tag name','video')
        wait.until(lambda d:d.execute_script('return arguments[0].readyState>=2 && !arguments[0].seeking',video))
        actual=video.get_property('currentTime')
        assert abs(actual-time)<.021,actual
        if dancer=='Smaller':
            assert ('0.024' in answer or '0.025' in answer) and 'mm' in answer and ('four' in answer.lower() or '4 separate' in answer or '4 times' in answer),answer
        else:
            assert 'left' in answer.lower() and 'right' in answer.lower() and ('brief' in answer.lower() or 'one' in answer.lower() or '1' in answer),answer
        turns.append(dict(question=question,answer=answer,citation=link.get_attribute('href'),seek_s=actual))
Path(__file__).with_name('open-arms-sole-chat.json').write_text(json.dumps(turns,indent=2)+'\n')
