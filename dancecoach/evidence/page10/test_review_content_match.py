"""Match a teacher review to the cited conversation and intervals even when the turn ID agrees."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

root = Path(__file__).resolve().parents[2]
timing, _, teacher, *_ = json.loads((root/'site/10/review/simulated-identity-review.json').read_text())
opts = webdriver.ChromeOptions()
opts.add_argument('--headless=new')
opts.add_argument('--no-sandbox')
results = []
with TemporaryDirectory(dir=Path.home()) as folder, webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=opts) as browser:
    browser.get('https://arpa.net.ai/dancecoach/10/review/')
    wait = WebDriverWait(browser, 20)
    def upload(field, value):
        path = Path(folder)/f'{field}-{len(results)}.json'
        path.write_text(json.dumps(value))
        browser.find_element('id',field).send_keys(str(path))
    upload('timing',timing)
    for case in ('question','answer','retry boundary','camera','original only','valid'):
        review = deepcopy(teacher)
        if case in ('question','answer'):
            review[case] += ' (revised)'
        elif case == 'retry boundary':
            review['intervals'][1]['first_frame'] += 1
        elif case == 'camera':
            review['intervals'][0]['camera'] = 2
        elif case == 'original only':
            review['intervals'].pop()
        upload('teacher', review)
        expected = ('Saved answer and citations loaded' if case=='valid' else
                    'differs from the saved conversation' if case in ('question','answer') else
                    'differ from the saved answer citations')
        message = wait.until(lambda b: (s if expected in (s:=b.find_element('id','status').text) else None))
        if case!='valid':
            assert not browser.find_element('id','results').text
        results.append(dict(case=case,status=message))
        browser.find_element('id','remove-teacher').click()
        wait.until(lambda b: b.find_element('id','remove-teacher').get_property('hidden'))
Path(__file__).with_name('review-content-match.json').write_text(json.dumps(results,indent=2)+'\n')
