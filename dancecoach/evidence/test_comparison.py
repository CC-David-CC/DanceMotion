import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait
o=webdriver.ChromeOptions();o.add_argument('--headless=new');o.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=o) as b:
 b.get('https://arpa.net.ai/dancecoach/5/')
 b.find_element('id','question').send_keys('Compare the frame delays after each cue and the two peak displacements in pixels.')
 b.find_element('css selector','form button').click()
 w=WebDriverWait(b,40)
 w.until(lambda b:len(b.find_elements('css selector','article button'))==2)
 answer=b.find_element('css selector','article p').text
 for n in ('6','7','12','18'):assert n in answer,answer
 for button,expected in zip(b.find_elements('css selector','article button'),(55/24,5.25)):
  button.click()
  w.until(lambda b:abs(b.execute_script("return document.querySelector('video').currentTime")-expected)<0.3)
 Path('dancecoach/evidence/comparison-browser.json').write_text(json.dumps(dict(answer=answer,verified_seek_targets_s=[55/24,5.25]),indent=2)+'\n')
