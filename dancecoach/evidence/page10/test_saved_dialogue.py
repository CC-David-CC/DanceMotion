"""Check each published conversation turn and both matched image citations on a phone-sized screen."""
import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import Select, WebDriverWait

here=Path(__file__).resolve().parent
timing,_,review=json.loads((here.parents[1]/'site/10/review/simulated-identity-review.json').read_text())
opts=webdriver.ChromeOptions()
opts.add_argument('--headless=new')
opts.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=opts) as b:
    b.set_window_size(400,800)
    b.get('https://arpa.net.ai/dancecoach/10/review/#identity-review')
    wait=WebDriverWait(b,20)
    wait.until(lambda _:len(Select(b.find_element('id','turn')).options)==len(timing['phrase_questions']))
    b.execute_cdp_cmd('Network.enable',{})
    b.execute_cdp_cmd('Network.emulateNetworkConditions',dict(offline=True,latency=0,downloadThroughput=0,uploadThroughput=0))
    select=Select(b.find_element('id','turn'))
    for i,q in enumerate(timing['phrase_questions']):
        select.select_by_value(str(i))
        content=b.find_element('id','results').text
        assert q['dialogue']['question'] in content and q['dialogue']['answer'] in content
        assert b.execute_script('return document.documentElement.scrollWidth<=innerWidth')
    for name in ('original','retry'):
        select.select_by_value(str(i))
        b.find_element('xpath',f'//button[starts-with(text(),"Open saved {name} images")]').click()
        panel=b.switch_to.active_element
        assert panel.get_attribute('data-interval')==name
        panel.find_element('xpath',f'.//button[text()="Inspect {name} peak"]').click()
        event=next(e for e in review['intervals'] if e['id']==name)
        wait.until(lambda _:panel.find_element('tag name','canvas').get_attribute('aria-label')==f'Camera 1 frame {event["peak_frame"]}')
print('Four saved turns and both linked intervals verified offline at mobile width.')
