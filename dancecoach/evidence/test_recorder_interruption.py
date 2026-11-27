"""Run under Xvfb in headed Chromium to exercise actual hidden/visible tab transitions."""
import json
from pathlib import Path
import time
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

options = webdriver.ChromeOptions()
for arg in ('--no-sandbox','--use-fake-ui-for-media-stream','--use-fake-device-for-media-stream'):
    options.add_argument(arg)
options.set_capability('goog:loggingPrefs', {'performance':'ALL'})
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as browser:
    browser.get('https://arpa.net.ai/dancecoach/3/')
    first = browser.current_window_handle
    wait = WebDriverWait(browser,15)
    def status():
        return browser.find_element('css selector','p[role=status]').text
    def click(name):
        el = browser.find_element('id',name)
        wait.until(lambda _:el.is_enabled())
        el.click()
    def switch_away_and_back():
        browser.switch_to.new_window('tab')
        browser.get('about:blank')
        time.sleep(.3)
        browser.close()
        browser.switch_to.window(first)
    def replay():
        browser.find_element('css selector','video').send_keys(' ')
        return wait.until(lambda _:browser.execute_script("const t=document.querySelector('video').currentTime;return t>.5 && t"))

    browser.execute_script("""
        window.visibilityLog=[];
        document.addEventListener('visibilitychange',()=>visibilityLog.push(document.visibilityState));
        const devices=navigator.mediaDevices;
        const get=devices.getUserMedia.bind(devices);
        devices.getUserMedia=async (...args)=>{
            await new Promise(resolve=>window.grant=resolve);
            window.testStream=await get(...args);
            return window.testStream;
        };
        window.restore=()=>{devices.getUserMedia=get};
    """)
    click('record')
    switch_away_and_back()
    browser.execute_script('grant()')
    wait.until(lambda _:'Camera start was interrupted' in status())
    assert browser.execute_script("return testStream.getTracks().every(t=>t.readyState==='ended')")
    browser.execute_script('restore()')
    click('record')
    wait.until(lambda _:'Recording on device' in status())
    browser.execute_script("window.capturedTrack=document.querySelector('video').srcObject.getVideoTracks()[0]")
    time.sleep(2.6)
    switch_away_and_back()
    wait.until(lambda _:'Replay the captured portion' in status())
    assert browser.execute_script("return capturedTrack.readyState==='ended'")
    visibility=browser.execute_script('return visibilityLog')
    assert visibility==['hidden','visible','hidden','visible'],visibility
    seconds=replay()
    click('keep')
    wait.until(lambda _:'Draft saved' in status())
    browser.refresh()
    wait.until(lambda _:'Draft saved' in status())
    replay()
    wait.until(lambda _:browser.find_element('id','private-status').text=='0 private submissions.')
    requests=[json.loads(entry['message'])['message'] for entry in browser.get_log('performance')]
    assert not any(e['method']=='Network.requestWillBeSent' and e['params']['request']['method']=='POST' for e in requests)
    click('discard')
    wait.until(lambda _:browser.find_element('id','record').is_enabled())
    result=dict(browser=browser.capabilities['browserVersion'],source='Virtual camera in headed Chromium under Xvfb',
                visibility=visibility,camera_start_interruption_released_track=True,active_interruption_released_track=True,
                preview_played_seconds=seconds,explicitly_kept_draft_played_after_reload=True,post_requests=0)
    Path(__file__).with_name('recorder-interruption-browser.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
