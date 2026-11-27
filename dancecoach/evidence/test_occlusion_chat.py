import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait
o=webdriver.ChromeOptions();o.add_argument('--headless=new');o.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=o) as b:
 b.get('https://arpa.net.ai/dancecoach/7/')
 b.find_element('id','question').send_keys('At 7.48 seconds which dancer blocked the leg point and which camera still saw it?')
 b.find_element('css selector','form button').click()
 w=WebDriverWait(b,40)
 cite=w.until(lambda b:next((v for v in b.find_elements('css selector','article button') if '7.48' in v.text),False))
 cite.click()
 w.until(lambda b:b.execute_script("return views.complete && views.naturalWidth>0 && views.currentSrc.endsWith('749.jpg')"))
 answer=b.find_element('css selector','article p').text
 assert '001' in answer and 'southeast' in answer.lower(),answer
 Path('dancecoach/evidence/page7/chat-browser.json').write_text(json.dumps(dict(answer=answer,frame=b.find_element('id','frame').get_attribute('value')),indent=2)+'\n')
