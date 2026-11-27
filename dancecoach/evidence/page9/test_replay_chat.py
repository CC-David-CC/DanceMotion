"""Exercise the deployed incremental replay, backwards seeking and evidence navigation."""
import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

url = 'https://arpa.net.ai/dancecoach/9/'
options = webdriver.ChromeOptions()
options.add_argument('--headless=new')
options.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'), options=options) as b:
    b.get(url)
    wait = WebDriverWait(b, 65)
    js = b.execute_script
    wait.until(lambda _: js("return document.querySelector('video').readyState>=2"))
    def ask(time, question):
        js("document.querySelector('video').currentTime=arguments[0]", time)
        wait.until(lambda _:js("return !document.querySelector('video').seeking"))
        b.find_element('css selector','textarea').send_keys(question)
        count=len(b.find_elements('css selector','article'))
        b.find_element('css selector','form button').click()
        wait.until(lambda _:len(b.find_elements('css selector','article'))>count)
        return b.find_elements('css selector','article')[-1]
    turns=[]
    first=ask(0,'What do you see now?')
    assert 'yet to arrive' in first.text and not first.find_elements('tag name','button')
    turns.append(first.text)
    current=ask(2.965,'How many image pixels above or below the shoulder is the right wrist in the latest observation?')
    assert '29' in current.text and 'above' in current.text.lower(),current.text
    seek=current.find_element('tag name','button')
    assert seek.text=='See 2.92 s',current.text
    seek.click()
    wait.until(lambda _:abs(js("return document.querySelector('video').currentTime")-2.905)<.01)
    turns.append(current.text)
    past=ask(4.065,'Earlier, in the sample at 0.52 seconds, was the right wrist above or below the shoulder?')
    assert 'below' in past.text.lower() and any(btn.text=='See 0.52 s' for btn in past.find_elements('tag name','button')),past.text
    turns.append(past.text)
    future=ask(1.045,'What does the camera show at 2.92 seconds?')
    assert any(term in future.text.lower() for term in ['unavailable','yet','unknown','cannot','no observation','not available']),future.text
    assert all(float(btn.text.split()[1])<=1. for btn in future.find_elements('tag name','button'))
    turns.append(future.text)
    Path(__file__).with_name('replay-chat-browser.json').write_text(json.dumps(dict(url=url,turns=turns),indent=2)+'\n')
    print(turns)
