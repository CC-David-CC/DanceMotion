"""Verify interval-only citations display every saved snapshot in the correct repetition."""
from pathlib import Path
import json
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

opts=webdriver.ChromeOptions()
opts.add_argument('--headless=new')
opts.add_argument('--no-sandbox')
fixture=Path(__file__).resolve().parents[2]/'site/10/review/simulated-raise.json'
intervals=json.loads(fixture.read_text())[-1]['replay_media']['intervals']
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=opts) as d:
 d.get('https://arpa.net.ai/dancecoach/10/review/')
 d.find_element('id','example').click()
 turns=[]
 for name,q in [('retry','On the retry did both shoes leave the floor?'),('retry','For how long?'),('original','And the original, how high off the floor was my shoe?')]:
  form=d.find_element('css selector','#example-chat form')
  form.find_element('tag name','textarea').send_keys(q)
  form.find_element('tag name','button').click()
  wait=WebDriverWait(d,50)
  wait.until(lambda b:len(b.find_elements('css selector','#example-answers article'))==len(turns)+1)
  article=d.find_elements('css selector','#example-answers article')[-1]
  answer=article.find_element('tag name','p').text
  print(answer,flush=True)
  assert 'cannot establish' in answer
  btn,=article.find_elements('tag name','button')
  assert btn.text=='Replay '+name+' · camera 1',btn.text
  d.execute_script(r"""
    window.framesShown=[];
    const observer=new MutationObserver(records=>{
      for(const {target} of records){
        if(target.matches('canvas') && target.closest('.saved-phrase')?.dataset.interval===arguments[0]){
          const match=/^Camera 1 frame (\d+)$/.exec(target.getAttribute('aria-label'));
          if(match && framesShown.at(-1)!==Number(match[1]))framesShown.push(Number(match[1]));
        }
      }
    });
    observer.observe(document.getElementById('results'),{subtree:true,attributes:true,attributeFilter:['aria-label']});
    window.stopObserving=()=>observer.disconnect();
  """,name)
  btn.click()
  panel=d.find_element('css selector',f'.saved-phrase[data-interval="{name}"]')
  expected=[row['frame'] for row in intervals[name]['frames']]
  seen=wait.until(lambda _:values if (values:=d.execute_script('return framesShown')).count(expected[-1]) else None)
  d.execute_script('stopObserving()')
  assert seen==expected,(seen,expected)
  turns.append(dict(question=q,answer=answer,citation=btn.text,frames_shown=seen))
Path(__file__).with_name('foot-contact-interval-playback.json').write_text(json.dumps(turns,indent=2)+'\n')
