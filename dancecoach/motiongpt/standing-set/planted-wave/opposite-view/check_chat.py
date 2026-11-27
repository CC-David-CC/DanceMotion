"""Ask about the camera change and follow the example citation on the public Page 6."""
import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

o=webdriver.ChromeOptions()
o.add_argument('--headless=new')
o.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=o) as b:
    b.get('https://arpa.net.ai/dancecoach/6/')
    wait=WebDriverWait(b,180)
    evidence=[]
    for i,q in enumerate(['On the supported wave, how many frames met both accuracy targets before and after moving the second camera to the opposite side?',
                          'Show me a frame where moving it helped. Where are the wrist markers in that example?']):
        form=b.find_element('css selector','form')
        form.find_element('tag name','textarea').send_keys(q)
        form.find_element('tag name','button').click()
        turn=wait.until(lambda d:d.find_elements('css selector','#history article')[i] if len(d.find_elements('css selector','#history article'))>i else None)
        reply=turn.find_element('tag name','p').text
        links=turn.find_elements('css selector','a[href*="wave-opposite-view.mp4"]')
        print(reply,[a.get_attribute('href') for a in links],flush=True)
        assert links
        if i==0:
            assert '25' in reply and '9' in reply
        else:
            link=next(a for a in links if '#t=3,3.2' in a.get_attribute('href'))
            link.click()
            wait.until(lambda d:b.execute_script("const v=arguments[0].querySelector('video');return v && v.readyState>=2 && Math.abs(v.currentTime-3)<.05",turn))
        evidence.append(dict(question=q,answer=reply,citations=[a.get_attribute('href') for a in links]))
    (Path(__file__).parent/'chat-browser.json').write_text(json.dumps(evidence,indent=2)+'\n')
