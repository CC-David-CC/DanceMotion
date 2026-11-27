"""Decode the deployed laptop's two phone codes and stream from both destinations."""
import json
from pathlib import Path

import cv2
import numpy as np
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

options=webdriver.ChromeOptions()
for flag in ('--headless=new','--no-sandbox','--use-fake-device-for-media-stream',
             '--use-fake-ui-for-media-stream','--window-size=1280,900'):
    options.add_argument(flag)
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as browser:
    browser.get('https://arpa.net.ai/dancecoach/9/live/')
    wait=WebDriverWait(browser,20)
    laptop=browser.current_window_handle
    browser.find_element('id','create').click()
    wait.until(lambda b:len(b.find_elements('css selector','#views a'))==2)
    try:
        phones=[]
        for slot, section in enumerate(browser.find_elements('css selector','#views > section'),1):
            section.find_element('xpath',f'.//summary[text()="Scan to connect camera {slot}"]').click()
            wait.until(lambda _:section.find_elements('css selector','svg path'))
            image=section.find_element('css selector','svg')
            png=cv2.imdecode(np.frombuffer(image.screenshot_as_png,np.uint8),cv2.IMREAD_GRAYSCALE)
            url,_,_=cv2.QRCodeDetector().detectAndDecode(png)
            assert url and url==section.find_element('tag name','a').get_attribute('href')
            browser.switch_to.new_window('tab')
            browser.get(url)
            assert browser.find_element('tag name','h1').text==f'Camera {slot}'
            browser.find_element('id','start').click()
            phones.append(browser.current_window_handle)
            browser.switch_to.window(laptop)
        wait.until(lambda b:all(x.text.startswith('Frame ') for x in b.find_elements('css selector','#views > section > p:first-of-type'))
                   and len(b.find_elements('css selector','#views > section > p:first-of-type'))==2)
        result=dict(decoded_codes=2,matched_slot_links=True,both_received_frames=True,source='Chromium virtual webcams')
    finally:
        browser.switch_to.window(laptop)
        browser.find_element('id','close').click()
        wait.until(lambda b:not b.find_elements('css selector','#views svg'))
    result['codes_removed_after_close']=True
    Path(__file__).with_name('room-qr-browser.json').write_text(json.dumps(result,indent=2)+'\n')
