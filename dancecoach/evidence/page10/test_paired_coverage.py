"""Check timing boundaries and wrist availability in the public export reviewer."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

here = Path(__file__).resolve().parent
site = 'https://arpa.net.ai/dancecoach/10/review/'
options = webdriver.ChromeOptions()
options.add_argument('--headless=new')
options.add_argument('--no-sandbox')

def camera(samples):
    return [dict(frame=i, draw_ms=t, clock_error_ms=e, wrist_measurable=w)
            for i, (t, e, w) in enumerate(samples, 1)]

# Includes an exact 250 ms bound, a 251 ms bound, an equal-distance tie,
# missing pose analysis, an untimed sample, and an extra competing frame.
a = camera([(1000,1,False),(2000,1,True),(3000,1,True),(4000,1,False),
            (5000,1,None),(6000,1,True),(7000,1,True),(None,1,False),(3010,1,False)])
b = camera([(1248,1,True),(2000,1,False),(3000,1,True),(4000,1,False),
            (5000,1,True),(6249,1,True),(6990,1,True),(7010,1,True)])
record = dict(protocol='rehearsal-v1',room_id='controlled-test',planned_camera_count=2,
              rehearsal_wrist='right',observations=[a,b],phrase_questions=[])
with TemporaryDirectory(dir=Path.home()) as tmp, webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as browser:
    browser.get(site)
    path = Path(tmp)/'paired.json'
    path.write_text(json.dumps(record))
    browser.find_element('id','timing').send_keys(str(path))
    result = WebDriverWait(browser,15).until(lambda _: next((p.text for p in browser.find_elements('css selector','#results p') if p.text.startswith('Paired right')),None))
    assert '1 both cameras, 1 camera 1 only, 1 camera 2 only, 1 neither' in result, result
    assert '1 pairs lacked an analysis result. Unpaired snapshots: camera 1, 4; camera 2, 3.' in result, result
    example = next(p.text for p in browser.find_elements('css selector','#results p') if 'Only camera' in p.text)
    assert 'frame 1 and camera 2 frame 1 were sampled at most 250 ms apart. Only camera 2' in example, example
    (here/'paired-wrist-review.json').write_text(json.dumps(dict(site=site,fixture='constructed browser-clock and pose flags',result=result,example=example),indent=2)+'\n')
    print(result,example)
