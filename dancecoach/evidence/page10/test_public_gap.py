"""Open the linked synthetic dropout fixture and traverse every published camera frame."""
import hashlib
import json
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import Select, WebDriverWait

here = Path(__file__).resolve().parent
fixture = here.parents[1]/'site/10/camera-gap/retry.json'
data = json.loads(fixture.read_text())
frames = data['gap']['frames']
options = webdriver.ChromeOptions()
options.add_argument('--headless=new')
options.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as browser:
    browser.execute_cdp_cmd('Emulation.setDeviceMetricsOverride',dict(width=390,height=844,deviceScaleFactor=1,mobile=True))
    browser.get('https://arpa.net.ai/dancecoach/10/')
    browser.find_element('css selector','a[href="camera-gap/"]').click()
    wait = WebDriverWait(browser,15)
    slider = wait.until(lambda d:d.find_element('css selector','.gap-replay input'))
    for i,f in enumerate(frames):
        browser.execute_script("arguments[0].value=arguments[1];arguments[0].dispatchEvent(new Event('input'))",slider,i)
        label='Camera 2 frame '+str(f['frame'])
        wait.until(lambda d:d.find_element('tag name','canvas').get_attribute('aria-label')==label)
    browser.find_element('css selector','.gap-replay button').click()
    wait.until(lambda d:d.find_element('tag name','canvas').get_attribute('aria-label')=='Camera 2 frame '+str(frames[0]['frame']))
    wait.until(lambda d:d.find_element('tag name','canvas').get_attribute('aria-label')==label)
    assert browser.find_element('id','comparison').text==data['comparison']
    assert browser.find_element('id','answer').text==data['answer']
    browser.find_element('id','disagree').click()
    def measurement():
        return browser.find_element('id','measurement').text
    wait.until(lambda _: 'frame 64' in measurement() and 'estimate -0.011' in measurement())
    canvas=browser.find_element('tag name','canvas')
    original=canvas.screenshot_as_png
    Select(browser.find_element('id','overlay')).select_by_value('center_80_percent')
    wait.until(lambda _: 'estimate 0.060' in measurement() and 'nearest render 0.092' in measurement())
    assert canvas.screenshot_as_png!=original
    Select(browser.find_element('id','overlay')).select_by_value('')
    wait.until(lambda _:measurement()=='')
(here/'public-gap-browser.json').write_text(json.dumps(dict(fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),
    viewport=[390,844],camera=2,inspected_frames=[f['frame'] for f in frames],played_to_end=True),indent=2)+'\n')
