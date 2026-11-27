import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait
o=webdriver.ChromeOptions();o.add_argument('--headless=new');o.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=o) as b:
 b.get('https://arpa.net.ai/dancecoach/7/')
 from selenium.webdriver.support.ui import Select
 w=WebDriverWait(b,45)
 def choose(id,value):
  Select(b.find_element('id',id)).select_by_value(value)
 def ask():
  count=len(b.find_elements('css selector','article'))
  b.find_element('id','question').send_keys('At 7.48 s was the dancer I mean blocking the point or being blocked? Identify them.')
  b.find_element('css selector','form button').click()
  w.until(lambda driver:len(driver.find_elements('css selector','article'))>count)
  return b.find_elements('css selector','article p')[-1].text
 choose('subject','dancer_001')
 first=ask()
 choose('subject','dancer_002')
 b.refresh()
 assert b.find_element('id','subject').get_attribute('value')=='dancer_002'
 second=ask()
 print(first,second)
 assert '001' in first and '002' in second
 assert 'blocked' in second.lower()
 Path('dancecoach/evidence/page7/corrected-subject.json').write_text(json.dumps(dict(first=first,corrected_after_reload=second),indent=2)+'\n')
