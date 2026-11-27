from pathlib import Path
import json
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait
o=webdriver.ChromeOptions()
o.add_argument('--headless=new');o.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=o) as b:
    b.set_window_size(420,850)
    b.get('https://arpa.net.ai/dancecoach/10/wrist-track/#arm-context')
    summary=b.find_element('css selector','#arm-context summary')
    if not b.find_element('id','arm-context').get_property('open'):summary.click()
    results=[]
    for video in b.find_elements('css selector','#arm-context video'):
        b.execute_script('arguments[0].muted=true;arguments[0].play();',video)
        WebDriverWait(b,15).until(lambda _:b.execute_script('return arguments[0].currentTime>.25',video))
        result=b.execute_script('const v=arguments[0];v.pause();return {source:v.currentSrc,duration:v.duration,width:v.videoWidth,height:v.videoHeight,time:v.currentTime}',video)
        assert result['width']==640 and result['height']==360
        results.append(result)
    assert len(results)==2
    print(results)
    Path(__file__).with_name('browser.json').write_text(json.dumps(results,indent=2)+'\n')
