"""Select, track, correct and discuss a single sample in the deployed review."""
import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

here=Path(__file__).resolve().parent
o=webdriver.ChromeOptions();o.add_argument('--headless=new');o.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=o) as b:
    b.set_window_size(420,850)
    b.get('https://arpa.net.ai/dancecoach/10/wrist-track/')
    wait=WebDriverWait(b,60)
    wait.until(lambda _:b.find_element('id','skip').is_enabled())
    def tap(pair):
        for c,p in zip(b.find_elements('css selector','main > .views canvas'),pair):
            b.execute_script('const [c,p]=arguments,r=c.getBoundingClientRect();c.dispatchEvent(new MouseEvent("click",{clientX:r.left+p[0]*r.width/320,clientY:r.top+p[1]*r.height/320}));',c,p)
    source=json.loads((here/'right912small-at_loss.json').read_text())['observations']
    tap(source[0]['points'])
    b.find_element('id','advance').click()
    wait.until(lambda _:'sample 2 of' in b.find_element('id','time').text)
    old=b.find_element('id','reading').text
    new_points=[p[:] for p in source[1]['points']]
    new_points[1][0]+=5
    tap(new_points)
    new=b.find_element('id','reading').text
    assert 'identified' in new,new
    questions=['How did my correction change the estimated depth at this sample? Show both readings.',
               'Did that change tell us that the dancer actually moved that far?',
               'What is the current corrected depth?']
    turns=[]
    for i,q in enumerate(questions):
        if i==2:
            b.refresh()
            wait.until(lambda _:'restored' in b.find_element('id','reading').text)
            assert len(b.find_elements('css selector','#answers article'))==2
            assert 'sample 2 of' in b.find_element('id','time').text
        b.find_element('id','question').send_keys(q);b.find_element('id','ask').click()
        wait.until(lambda _:len(b.find_elements('css selector','#answers article'))>i)
        article=b.find_elements('css selector','#answers article')[-1]
        answer=article.find_element('tag name','p').text
        buttons=article.find_elements('tag name','button');cites=[x.text for x in buttons]
        print(answer,cites,flush=True)
        if i==0:
            assert {s.split()[-1] for s in cites}>={'2','3'}
        if i==2:assert '3' in [s.split()[-1] for s in cites]
        for btn in buttons:
            btn.click()
            wait.until(lambda _:len(article.find_elements('tag name','canvas'))==2 and btn.text in article.find_element('tag name','figcaption').text)
        turns.append(dict(question=q,answer=answer,citations=cites))
    b.find_element('id','reset').click()
    assert not b.find_elements('css selector','#answers article') and not b.find_element('id','ask').is_enabled()
    (here/'wrist-chat.json').write_text(json.dumps(dict(tracked=old,corrected=new,turns=turns,reload_restored=True,reset_cleared=True),indent=2)+'\n')
