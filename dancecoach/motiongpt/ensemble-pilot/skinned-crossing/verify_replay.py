import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait
options=webdriver.ChromeOptions()
options.add_argument('--headless=new');options.add_argument('--no-sandbox')
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--carry',action='store_true')
carry=parser.parse_args().carry
panel='carry' if carry else 'skinned'
records=[]
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as b:
    b.set_window_size(420,850)
    for page in ['travel','crossing']:
        b.get('https://arpa.net.ai/dancecoach/7/'+page+'/#'+panel)
        video=b.find_element('css selector','#'+panel+' video')
        b.execute_script('arguments[0].muted=true;arguments[0].play()',video)
        WebDriverWait(b,15).until(lambda _:b.execute_script('return arguments[0].currentTime>.1',video))
        target=1.08
        if carry:
            button=b.find_element('css selector','#carry button')
            target=(int(button.get_attribute('data-frame'))+.25)/50
            button.click()
        else:b.execute_script('arguments[0].pause();arguments[0].currentTime=1.08',video)
        WebDriverWait(b,5).until(lambda _:b.execute_script('return !arguments[0].seeking',video))
        info=b.execute_script('const v=arguments[0];return [v.videoWidth,v.videoHeight,v.duration,v.currentTime]',video)
        assert info[:2]==[1280,480] and abs(info[2]-2.02)<.002 and abs(info[3]-target)<.002
        records.append(dict(page=page,width=info[0],height=info[1],duration_s=info[2],seek_s=info[3]))
(Path(__file__).parent/('carry/browser.json' if carry else 'browser.json')).write_text(json.dumps(records,indent=2)+'\n')
