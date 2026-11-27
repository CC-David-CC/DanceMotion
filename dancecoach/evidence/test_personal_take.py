import hashlib,json,requests
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait
base='https://arpa.net.ai/dancecoach'
data=Path('dancecoach/site/1/phrase-v2.mp4').read_bytes()
r=requests.post(base+'/private/takes',headers={'origin':'https://arpa.net.ai','content-type':'video/mp4','x-content-sha256':hashlib.sha256(data).hexdigest()},data=data)
r.raise_for_status()
try:
 opts=webdriver.ChromeOptions()
 opts.add_argument('--headless=new')
 opts.add_argument('--no-sandbox')
 with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=opts) as b:
  b.get(base+'/4/')
  b.add_cookie(dict(name='dancecoach_owner',value=r.cookies['dancecoach_owner'],path='/dancecoach/private'))
  b.refresh()
  wait=WebDriverWait(b,60)
  wait.until(lambda b:b.find_element('id','analyze').is_enabled())
  b.find_element('id','analyze').click()
  wait.until(lambda b:'192 frames analyzed' in b.find_element('css selector','[role=status]').text)
  b.execute_script("const f=document.querySelector('#frame');f.value=96;f.dispatchEvent(new Event('input'))")
  wait.until(lambda b:b.execute_script("return !document.querySelector('video').seeking && Math.abs(document.querySelector('video').currentTime-4)<0.01"))
  b.find_element('id','diagnostic').click()
  measurement=b.find_element('id','measurement').text
  assert '4.000 s' in measurement
  print(measurement)
  b.find_element('css selector','textarea').send_keys('Where is the estimated left wrist in this frame?')
  b.find_element('css selector','#chat button').click()
  cite=wait.until(lambda b:b.find_element('css selector','#dialog article button'))
  assert cite.text=='See 4.000 s',cite.text
  b.execute_script("document.querySelector('video').currentTime=1")
  cite.click()
  wait.until(lambda b:b.execute_script("return !document.querySelector('video').seeking && Math.abs(document.querySelector('video').currentTime-4)<0.01"))
  answer=b.find_element('css selector','#dialog article p').text
  assert '325.7' in answer and '241.3' in answer,answer
  b.execute_script("const f=document.querySelector('#frame');f.value=72;f.dispatchEvent(new Event('input'))")
  b.find_element('css selector','textarea').send_keys('Compare the estimated left wrist coordinates now with the frame we just discussed. Give the coordinates for both times.')
  b.find_element('css selector','#chat button').click()
  wait.until(lambda b:len(b.find_elements('css selector','#dialog article'))==2)
  turn=b.find_elements('css selector','#dialog article')[-1]
  seeks=turn.find_elements('css selector','button')
  assert [e.text for e in seeks]==['See 3.000 s','See 4.000 s'],turn.text
  rows=requests.get(base+'/private/takes/'+r.json()['id']+'/observations',cookies=r.cookies)
  rows.raise_for_status()
  for i in (72,96):
   points=json.loads(rows.text.splitlines()[i])['pixel_xy']
   xy=next(xy for key,xy in points.items() if 'left' in key.lower() and 'wrist' in key.lower())
   for value in xy: assert str(round(value,1)) in turn.text,turn.text
  for e,t in zip(seeks,(3,4)):
   e.click()
   wait.until(lambda b:b.execute_script("return !document.querySelector('video').seeking && Math.abs(document.querySelector('video').currentTime-arguments[0])<0.01",t))
  Path('dancecoach/evidence/page4/follow-up-browser.json').write_text(json.dumps(dict(mode='raw checkpoint diagnostic',fixture='phrase-v2.mp4',first_frame=96,next_frame=72,reply=turn.text),indent=2)+'\n')
  Path('dancecoach/evidence/page4/live-browser.json').write_text(json.dumps(dict(mode='raw checkpoint diagnostic',url=base+'/4/',fixture='phrase-v2.mp4',frames=192,answer=answer,citation=cite.text,seek_seconds=4),indent=2)+'\n')
finally:
 requests.delete(base+'/private/takes/'+r.json()['id'],cookies=r.cookies).raise_for_status()
