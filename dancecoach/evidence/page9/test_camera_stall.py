"""Pause a real browser preview while its fake webcam track remains active."""
import json
import re
import time
import sys
from contextlib import ExitStack
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

with ExitStack() as stack:
    def client():
        options=webdriver.ChromeOptions()
        for flag in ('--headless=new','--no-sandbox','--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream'):
            options.add_argument(flag)
        return stack.enter_context(webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options))
    laptop,phone=client(),client()
    laptop.get('https://arpa.net.ai/dancecoach/9/live/')
    laptop.find_element('id','create').click()
    wait=WebDriverWait(laptop,20)
    sender=WebDriverWait(phone,15)
    def status():
        return laptop.find_element('css selector','#views p').text
    try:
        link=wait.until(lambda b:b.find_element('css selector','#views a')).get_attribute('href')
        phone.get(link)
        fallback='--fallback' in sys.argv
        if fallback:
            phone.execute_script("document.querySelector('video').requestVideoFrameCallback=undefined")
        phone.execute_script("""
          window.uploads=0;
          const send=window.fetch.bind(window);
          window.fetch=(path,opts)=>{if(opts?.method==='PUT')uploads++;return send(path,opts);};
        """)
        phone.find_element('id','start').click()
        wait.until(lambda _:status().startswith('Frame '))
        phone.execute_script("document.querySelector('video').pause()")
        sender.until(lambda b:'Waiting for a new' in b.find_element('css selector','[role=status]').text)
        wait.until(lambda _:'Showing last frame' in status())
        frozen=status()
        count=phone.execute_script('return uploads')
        time.sleep(1.7)
        assert count==phone.execute_script('return uploads')
        assert not phone.find_element('id','mark-reference').is_enabled()
        assert status()==frozen
        old_frame=int(re.search(r'last frame (\d+)',frozen)[1])
        phone.execute_script("document.querySelector('video').play()")
        wait.until(lambda _:status().startswith('Frame ') and int(status().split()[1])>old_frame)
        sender.until(lambda b:b.find_element('id','mark-reference').is_enabled())
        Path(__file__).with_name('camera-stall-fallback-browser.json' if fallback else 'camera-stall-browser.json').write_text(json.dumps(dict(
            fixture='Deployed laptop and phone Chromium clients with a synthetic webcam; paused then resumed phone preview',
            uploads_while_stalled=0,last_frame=old_frame,laptop_message=frozen,
            resumed_frame=int(status().split()[1]),reference_marking_resumed=True),indent=2)+'\n')
    finally:
        close=laptop.find_element('id','close')
        if close.is_displayed():close.click()
