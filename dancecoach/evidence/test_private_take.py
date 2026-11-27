"""Live UI check. Use a dedicated empty test account and Chromium's synthetic camera."""
import json
import time
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait

options=webdriver.ChromeOptions()
for arg in ('--headless','--use-fake-ui-for-media-stream','--use-fake-device-for-media-stream'):
    options.add_argument(arg)
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as b:
    b.get('https://arpa.net.ai/dancecoach/3/')
    wait=WebDriverWait(b,20)
    def element(selector):
        return b.find_element(By.CSS_SELECTOR,selector)
    def click(selector):
        wait.until(lambda _: element(selector).is_enabled())
        element(selector).click()
    click('#record')
    wait.until(lambda _:element('#stop').is_enabled())
    time.sleep(2)
    click('#stop')
    click('#keep')
    b.refresh()
    wait.until(lambda _:element('video').get_property('videoWidth')>0)
    wait.until(lambda _:element('#private-status').text=='0 private submissions.')
    click('#submit')
    wait.until(lambda _:element('#private-status').text.startswith('Private submission verified'))
    click('#takes button')
    wait.until(lambda _:element('#takes video').get_property('currentTime')>0)
    click('#takes button:nth-of-type(2)')
    b.switch_to.alert.accept()
    wait.until(lambda _:element('#private-status').text=='0 private submissions.')
    b.refresh()
    wait.until(lambda _:element('video').get_property('videoWidth')>0)
    click('#discard')
    wait.until(lambda _:element('#record').is_enabled())
    result=dict(browser=b.capabilities['browserVersion'],camera='synthetic',status='passed',
                checks=['kept local replay after reload','explicit private submit','private copy playback',
                        'server deletion','local draft survives server deletion','local discard'])
    Path(__file__).with_name('private-browser.json').write_text(json.dumps(result,indent=2)+'\n')
