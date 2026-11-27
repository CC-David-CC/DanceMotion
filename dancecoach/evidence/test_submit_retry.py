"""Lose the first upload receipt, reload, then retry the retained draft concurrently."""
import json
import time
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

options=webdriver.ChromeOptions()
for flag in ('--headless=new','--no-sandbox','--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream'):
    options.add_argument(flag)
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as browser:
    browser.get('https://arpa.net.ai/dancecoach/3/')
    wait=WebDriverWait(browser,20)
    def el(key):
        return browser.find_element('id',key)
    def click(key):
        wait.until(lambda _:el(key).is_enabled())
        el(key).click()
    wait.until(lambda _:el('private-status').text=='0 private submissions.')
    click('record')
    wait.until(lambda _:el('stop').is_enabled())
    time.sleep(1.5)
    click('stop')
    click('keep')
    browser.execute_script("""
      const original=window.fetch.bind(window);
      window.fetch=async(path,options)=>{
        const res=await original(path,options);
        if(String(path).endsWith('/private/takes') && options?.method==='POST' && res.ok){
          window.savedReceipt=await res.json(); throw Error('Test lost the receipt');
        }
        return res;
      };
    """)
    click('submit')
    wait.until(lambda _:'Tap Submit to retry' in el('private-status').text)
    first=browser.execute_script('return window.savedReceipt')
    try:
        browser.refresh()
        wait.until(lambda _:el('private-status').text=='1 private submissions.')
        browser.execute_script("""
          const original=window.fetch.bind(window);
          window.fetch=async(path,options)=>{
            if(String(path).endsWith('/private/takes') && options?.method==='POST'){
              const responses=await Promise.all([original(path,options),original(path,options)]);
              window.retryReceipts=await Promise.all(responses.map(r=>r.clone().json()));
              return responses[0];
            }
            return original(path,options);
          };
        """)
        click('submit')
        wait.until(lambda _:el('private-status').text.startswith('Private submission verified'))
        assert browser.execute_script('return window.retryReceipts')==[first,first]
        assert len(browser.find_elements('css selector','#takes li'))==1
        browser.find_element('css selector','#takes button').click()
        wait.until(lambda _:browser.find_element('css selector','#takes video').get_property('currentTime')>.3)
    finally:
        browser.refresh()
        wait.until(lambda _:browser.find_elements('css selector','#takes li'))
        browser.find_element('css selector','#takes button:nth-of-type(2)').click()
        browser.switch_to.alert.accept()
        wait.until(lambda _:el('private-status').text=='0 private submissions.')
    Path(__file__).with_name('submit-retry-browser.json').write_text(json.dumps(dict(
        fixture='Synthetic camera, fresh desktop Chromium profile on public Page 3',
        bytes=first['bytes'],lost_receipt=True,reloaded_saved_draft=True,
        concurrent_retries=2,identical_receipts=True,submitted_copies=1,
        played_server_copy=True,deleted_test_copy=True),indent=2)+'\n')
