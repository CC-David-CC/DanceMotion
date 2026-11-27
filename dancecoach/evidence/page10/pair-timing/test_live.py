"""Check both public laptop modes with two camera streams and known capture timestamps."""
import json
from pathlib import Path
from urllib.parse import urlsplit,parse_qs
from urllib.request import Request,urlopen
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

here=Path(__file__).resolve().parent
jpeg=(here.parents[2]/'observer/live-pose/pose.jpg').read_bytes()
options=webdriver.ChromeOptions()
options.add_argument('--headless=new');options.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as b:
    wait=WebDriverWait(b,20)
    b.get('https://arpa.net.ai/dancecoach/9/live/')
    b.find_element('id','create').click()
    try:
        links=wait.until(lambda d:d.find_elements('css selector','#views a'))
        params=[parse_qs(urlsplit(a.get_attribute('href')).fragment) for a in links]
        endpoint='https://arpa.net.ai/dancecoach/private/rooms/'+params[0]['room'][0]
        def clock():
            with urlopen(Request(endpoint+'/1/clock',headers={'Authorization':'Bearer '+params[0]['key'][0]}),timeout=10) as r:
                return json.load(r)['room_ms']
        start=wait.until(lambda _: (t if (t:=clock())>400 else False))-300
        def send(slot,stamp,frame):
            h={'Authorization':'Bearer '+params[slot-1]['key'][0],'Content-Type':'image/jpeg','X-Draw-Room-Ms':str(stamp),
               'X-Clock-Error-Ms':'2','X-Camera-Source':str(slot)*32}
            with urlopen(Request(endpoint+'/'+str(slot),data=jpeg,method='PUT',headers=h),timeout=10):pass
            wait.until(lambda d:d.find_elements('css selector','#views > section > p:first-of-type')[slot-1].text.startswith('Frame '+str(frame)+' ·'))
        send(1,start,1);send(2,start,1);send(1,start+160,2)
        def compare(expected):
            b.find_element('id','pair').click()
            wait.until(lambda d:expected in d.find_element('id','paired').text)
            return b.find_element('id','paired').text
        fixed=compare('sampling gap 160 ms')
        b.find_element('id','align-recent').click()
        aligned=compare('sampling gap 0 ms')
        assert '160 ms before the newest camera sample' in aligned
        assert 'Camera 1 · frame 1' in aligned and 'Camera 2 · frame 1' in aligned
        send(1,start+350,3)
        unavailable=compare('No pair within 250 ms')
        assert not b.find_elements('css selector','#paired canvas')
        (here/'live-browser.json').write_text(json.dumps(dict(latest=fixed,aligned=aligned,stalled=unavailable),indent=2)+'\n')
    finally:b.find_element('id','close').click()
