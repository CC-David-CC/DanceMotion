import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait
o=webdriver.ChromeOptions();o.add_argument('--headless=new');o.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=o) as b:
 b.get('https://arpa.net.ai/dancecoach/6/')
 b.find_element('id','question').send_keys('When was the first measured impact outside the soles and what were the loads?')
 b.find_element('css selector','form button').click()
 w=WebDriverWait(b,40)
 cite=w.until(lambda b:next((v for v in b.find_elements('css selector','article button') if '1.45' in v.text),False))
 cite.click()
 w.until(lambda b:b.find_element('id','loads').text.startswith('1.45 s') and b.execute_script("return !clip.seeking"))
 answer=b.find_element('css selector','article p').text
 assert '1423' in answer.replace(',','')
 Path('dancecoach/evidence/page6/chat-browser.json').write_text(json.dumps(dict(answer=answer,loads=b.find_element('id','loads').text),indent=2)+'\n')
