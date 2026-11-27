"""Replay a submitted synthetic recording after local removal and a failed media load."""
import json
import time
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

options=webdriver.ChromeOptions()
for arg in ('--headless=new','--no-sandbox','--use-fake-ui-for-media-stream','--use-fake-device-for-media-stream','--window-size=412,850'):
    options.add_argument(arg)
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as b:
    wait=WebDriverWait(b,25)
    def node(selector):
        return b.find_element('css selector',selector)
    def click(selector):
        wait.until(lambda _:node(selector).is_enabled())
        node(selector).click()
    b.get('https://arpa.net.ai/dancecoach/3/')
    wait.until(lambda _:node('#private-status').text=='0 private submissions.')
    click('#record')
    wait.until(lambda _:node('#stop').is_enabled())
    time.sleep(2.5)
    click('#stop')
    click('#keep')
    click('#submit')
    wait.until(lambda _:node('#private-status').text.startswith('Private submission verified'))
    try:
        click('#discard')
        wait.until(lambda _:node('#record').is_enabled())
        b.refresh()
        wait.until(lambda _:node('#private-status').text=='1 private submissions.')
        wait.until(lambda _:node('#record').is_enabled())
        assert node('main > video').get_property('currentSrc')==''
        b.execute_cdp_cmd('Network.enable',{})
        b.execute_cdp_cmd('Network.setBlockedURLs',{'urls':['*/dancecoach/private/takes/*']})
        click('#takes button')
        wait.until(lambda _:'try again' in node('#private-status').text)
        b.execute_cdp_cmd('Network.setBlockedURLs',{'urls':[]})
        click('#takes button')
        wait.until(lambda _:node('#takes video').get_property('currentTime')>.5)
        playback=b.execute_script("""
          const v=document.querySelector('#takes video');
          v.pause();
          return {played_s:v.currentTime,width:v.videoWidth,height:v.videoHeight,
                  server_source:new URL(v.currentSrc).pathname.startsWith('/dancecoach/private/takes/'),
                  players:document.querySelectorAll('#takes video').length};
        """)
        assert playback['server_source'] and playback['players']==1 and playback['width']>0
    finally:
        b.execute_cdp_cmd('Network.setBlockedURLs',{'urls':[]})
        click('#takes button:nth-of-type(2)')
        b.switch_to.alert.accept()
        wait.until(lambda _:node('#private-status').text=='0 private submissions.')
    Path(__file__).with_name('submitted-replay-browser.json').write_text(json.dumps(dict(
        fixture='Desktop Chromium narrow viewport and synthetic camera',browser=b.capabilities['browserVersion'],
        draft_removed_before_reload=True,failed_media_request_retried=True,submitted_copy=playback,
        deleted_synthetic_submission=True),indent=2)+'\n')
