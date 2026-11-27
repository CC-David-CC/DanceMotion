from pathlib import Path
import json
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import Select,WebDriverWait

here=Path(__file__).resolve().parent
options=webdriver.ChromeOptions();options.add_argument('--headless=new');options.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as browser:
    browser.set_window_size(420,850)
    wait=WebDriverWait(browser,25)
    browser.get('https://arpa.net.ai/dancecoach/10/wrist-track/')
    by=lambda ident:browser.find_element('id',ident)
    Select(by('take')).select_by_value('wave914small')
    wait.until(lambda _: 'of 25' in by('time').text)
    by('suggest').click()
    assert 'No stereo suggestion' in by('suggest-status').text
    by('skip').click()
    wait.until(lambda _: 'Inspect the purple' in by('suggest-status').text)
    def draft():
        return browser.execute_script("return JSON.parse(sessionStorage.getItem('dancecoach.wrist-review.tab.v1'));")
    assert len(draft()['history'])==1 and draft()['points']==[None,None]
    sample=json.loads((here.parents[12]/'site/10/wrist-track/wave914small/suggestions.json').read_text())['samples']['10']
    for canvas,pair in zip(browser.find_elements('css selector','.views canvas'),sample):
        browser.execute_script('const [c,[x,y]]=arguments,r=c.getBoundingClientRect();c.dispatchEvent(new MouseEvent("click",{clientX:r.left+x*r.width/320,clientY:r.top+y*r.height/320}));',canvas,pair)
    row=draft()['history'][-1]
    assert row['visible_suggestion']['shown_during_tap']==[True,True] and row['xyz_front_camera_mm']
    browser.refresh()
    wait.until(lambda _:'Review restored' in by('reading').text)
    assert by('suggest').is_selected()
    by('question').send_keys('What model aid was visible for this wrist measurement and who selected the final points?')
    by('ask').click()
    wait.until(lambda _:len(draft()['turns'])>0)
    turn=draft()['turns'][-1]
    assert 'vitpose' in turn['answer'].lower() and 'reviewer' in turn['answer'].lower(),turn
    print(turn['answer'])
    (here/'browser.json').write_text(json.dumps(dict(tick=10,no_initial_suggestion=True,overlay_alone_recorded=False,
        observation=row,restored=True,answer=turn),indent=2)+'\n')
