"""Check the optional live crop search against the saved full-frame control."""
import json
from itertools import groupby
from pathlib import Path
from urllib.parse import urlsplit,parse_qs

import requests
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

folder=Path(__file__).resolve().parent/'moving-pair'
scores=json.loads((folder/'second-search.json').read_text())
pairs=[r for r in scores if r['mode']=='pair']
controls=[r for r in scores if r['mode']!='pair']
options=webdriver.ChromeOptions()
options.add_argument('--headless=new')
options.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as b:
    b.get('https://arpa.net.ai/dancecoach/9/live/')
    wait=WebDriverWait(b,20)
    b.find_element('id','pose').click()
    b.find_element('id','search-second').click()
    b.find_element('id','create').click()
    link=wait.until(lambda d:d.find_element('css selector','#views a')).get_attribute('href')
    params=parse_qs(urlsplit(link).fragment)
    path='https://arpa.net.ai/dancecoach/private/rooms/'+params['room'][0]+'/1'
    screens=[]
    try:
        for seq,row in enumerate(pairs,1):
            requests.put(path,data=(folder/row['frame']).read_bytes(),headers={
                'Authorization':'Bearer '+params['key'][0],'Content-Type':'image/jpeg'},timeout=10).raise_for_status()
            label=wait.until(lambda d:(s if (s:=d.find_element('css selector','#views p').text).startswith(f'Frame {seq} ·') else None))
            assert 'Multiple poses detected' in label,label
            assert ('found in cropped view' in label)==(row['initial']==1),label
            screens.append(label)
        matches=b.execute_async_script("""
            const [rows,done]=arguments;
            import('./inspect-pose.js').then(({matchShoulders:m})=>done(rows.slice(1).map((r,i)=>
              m(rows[i].candidates,r.candidates,[480,320]))));
        """,pairs)
        small=folder.parent/'raise-scale/160/14.jpg'
        requests.put(path,data=small.read_bytes(),headers={
            'Authorization':'Bearer '+params['key'][0],'Content-Type':'image/jpeg'},timeout=10).raise_for_status()
        center_label=wait.until(lambda d:(s if 'pose found in center crop' in
            (s:=d.find_element('css selector','#views p').text) else None))
        edge=folder.parent/'raise-scale/edge-both/02.jpg'
        requests.put(path,data=edge.read_bytes(),headers={
            'Authorization':'Bearer '+params['key'][0],'Content-Type':'image/jpeg'},timeout=10).raise_for_status()
        edge_label=wait.until(lambda d:(s if 'left and right crop' in
            (s:=d.find_element('css selector','#views p').text) else None))
        assert 'Multiple poses detected' in edge_label
    finally:
        b.find_element('id','close').click()
correct=[m is not None and [pairs[i+1]['panels'][j] for j in m]==pairs[i]['panels'] and
         set(pairs[i]['panels'])=={0,1} for i,m in enumerate(matches)]
report=dict(paired_frames=len(screens),extra_pair_detections=sum('found in cropped view' in s for s in screens),
    correct_pair_transitions=sum(correct),accepted_wrong=sum(m is not None and not ok for m,ok in zip(matches,correct)),
    longest_correct_run_frames=max((1+sum(1 for _ in group) for ok,group in groupby(correct) if ok),default=1),
    one_person_controls=len(controls),two_detections_on_controls=sum(r['extended']==2 for r in controls),screens=screens,small_dancer=center_label,edge_pair=edge_label)
(folder/'second-search-browser.json').write_text(json.dumps(report,indent=2)+'\n')
print({k:v for k,v in report.items() if k!='screens'})
