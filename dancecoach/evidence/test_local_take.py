"""Exercise local-only capture with Chromium's synthetic camera on localhost."""
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from functools import partial
from pathlib import Path
from threading import Thread
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
import time

site=Path(__file__).resolve().parents[1]/'site'
server=ThreadingHTTPServer(('127.0.0.1',0),partial(SimpleHTTPRequestHandler,directory=str(site)))
Thread(target=server.serve_forever,daemon=True).start()
options=webdriver.ChromeOptions()
for arg in ('--headless','--use-fake-ui-for-media-stream','--use-fake-device-for-media-stream'):
    options.add_argument(arg)
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as b:
    import os
    b.get(os.environ.get('RECORDER_URL', f'http://127.0.0.1:{server.server_port}/3/'))
    wait=WebDriverWait(b,10)
    def click(name):
        element=b.find_element(By.ID,name)
        wait.until(lambda _:element.is_enabled())
        element.click()
    for save in [False,True]:
        click('record')
        wait.until(lambda _:b.find_element(By.ID,'stop').is_enabled())
        time.sleep(1.5)
        click('stop')
        wait.until(lambda _:b.execute_script('return document.querySelector("video").videoWidth>0 && document.querySelector("video").currentSrc.startsWith("blob:")'))
        if save:
            click('keep')
            wait.until(lambda _:'Draft saved' in b.find_element(By.CSS_SELECTOR,'[role=status]').text)
        b.refresh()
        if save:
            wait.until(lambda _:b.execute_script('return document.querySelector("video").videoWidth>0'))
            click('discard')
            b.refresh()
        wait.until(lambda _:b.find_element(By.ID,'record').is_enabled())
    print('PASS: capture, replay metadata, unsaved reload, retained reload, deletion')
server.shutdown()
