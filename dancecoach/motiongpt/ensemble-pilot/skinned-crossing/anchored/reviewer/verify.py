"""Use projected hip centers as reproducible reviewer taps in the deployed synthetic fixture."""
from pathlib import Path
import json
import numpy as np
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait
here=Path(__file__).resolve().parent
scene=here.parent/'placement/wave'
options=webdriver.ChromeOptions()
options.add_argument('--headless=new');options.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as b:
    wait=WebDriverWait(b,55)
    b.set_window_size(420,850)
    b.get('https://arpa.net.ai/dancecoach/7/identify/')
    def read():
        return b.execute_script("return JSON.parse(sessionStorage.getItem('dancecoach.page7.reidentify.v1'))")
    def mark(t,person):
        wait.until(lambda _:f'Frame {t} ' in b.find_element('id','step').text)
        for c,v in zip(b.find_elements('tag name','canvas'),['front','orbit']):
            point=np.load(scene/(v+'-targets.npy'))[t,person,[1,2]].mean(0)/[640,480]
            b.execute_script('const [c,p]=arguments,r=c.getBoundingClientRect();c.dispatchEvent(new MouseEvent("click",{clientX:r.left+r.width*p[0],clientY:r.top+r.height*p[1]}));',c,point.tolist())
        wait.until(lambda _:b.find_element('id','save').is_enabled())
        b.find_element('id','save').click()
    mark(16,0)
    initial=read()['reviews'][0]
    assert 'later' not in initial
    b.refresh();mark(34,0)
    first=read()['reviews'][0]
    print('Initial outcome',first['outcome'],first['offsets'],flush=True)
    assert initial['proposal']==first['proposal']
    field=b.find_element('name','question')
    field.send_keys('Compare my two observations. Did the model find the dancer I selected again, and what evidence supports that?')
    b.find_element('css selector','form button').click()
    wait.until(lambda _:len(b.find_elements('css selector','#answers article'))==1)
    turn=read()['turns'][0]
    assert {e['frame'] for e in turn['events']}=={16,34},turn
    for link in b.find_elements('css selector','#answers button'):
        link.click()
        assert link.text.split()[-1] in b.find_element('id','step').text
    field.send_keys('In the diagonal view, was my dancer’s left wrist higher relative to their shoulder at 0.68 s than at 0.32 s? Give both estimated values in projected arm lengths.')
    b.find_element('css selector','form button').click()
    wait.until(lambda _:len(b.find_elements('css selector','#answers article'))==2)
    movement=read()['turns'][-1]
    assert {e['frame'] for e in movement['events']}=={16,34},movement
    for link in b.find_elements('css selector','#answers article:last-child button'):
        link.click()
        wait.until(lambda _:b.find_element('id','arm-note').is_displayed())
    field.send_keys('At the later instant, did my dancer clear shoulder level with the left wrist? Do both cameras support that?')
    b.find_element('css selector','form button').click()
    wait.until(lambda _:len(b.find_elements('css selector','#answers article'))==3)
    clearance=read()['turns'][-1]
    link=next(btn for btn in b.find_elements('css selector','#answers article:last-child button') if btn.text.endswith('34'))
    link.click()
    wait.until(lambda _:'Left (pink): camera estimates disagree' in b.find_element('id','arm-note').text)
    assert any(w in clearance['answer'].lower() for w in ('disagree','conflict','inconsistent','contradict')),clearance
    print(clearance['answer'],flush=True)
    audit=[]
    for event in sorted(movement['events'],key=lambda e:e['frame']):
        for camera,source in [('diagonal','orbit'),('front','front')]:
            t=event['frame']
            pts=np.load(scene/(source+'-targets.npy'))[t,0,[16,18,20]]
            target=float((pts[0,1]-pts[2,1])/np.linalg.norm(np.diff(pts,axis=0),axis=1).sum())
            estimate=event['projected_arms'][camera]['left']['wrist_above_shoulder_arm_lengths']
            audit.append(dict(frame=t,camera=camera,estimated=estimate,simulator=target))
    print(movement['answer'],audit,flush=True)
    (here/'arm-audit.json').write_text(json.dumps(dict(turn=movement,clearance=clearance,ground_truth_comparison=audit),indent=2)+'\n')
    b.find_element('id','restart').click();mark(16,1);mark(34,0)
    later=read()['reviews'][-1]
    assert later['supersedes']==first['id'] and later['outcome']=='disagreement',later
    b.refresh()
    assert 'differs' in b.find_element('id','status').text and not b.find_elements('css selector','#answers article')
    b.find_element('id','restart').click();mark(16,0)
    b.find_element('id','uncertain').click()
    b.refresh()
    assert 'unverified' in b.find_element('id','status').text
    b.find_element('name','question').send_keys('After my latest review, can you confirm that it was the same dancer?')
    b.find_element('css selector','form button').click()
    wait.until(lambda _:len(b.find_elements('css selector','#answers article'))==1)
    uncertain=read()['turns'][-1]
    assert any(w in uncertain['answer'].lower() for w in ('unverified','cannot','unable','uncertain')),uncertain
    (here/'browser.json').write_text(json.dumps(dict(first=first,second=later,turn=turn,uncertain=uncertain,synthetic_reviewer=True),indent=2)+'\n')
