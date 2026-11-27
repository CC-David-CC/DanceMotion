"""Check a deployed coverage comparison and the video seek for a follow-up."""
import json
from pathlib import Path
import shutil
import sys

from playwright.sync_api import sync_playwright

flow = '--flow' in sys.argv
questions = ('Compare right wrist measurement coverage on the first and second repetitions of the planted wave on black. How many frames in each?',
             'Show me the second one. Did the observer have a right wrist measurement at either reference crossing?')
prefix, interval, start, numbers = 'planted-black-repetition-', '1.76,3.8', 1.76, ('22','88','102')
if flow:
    questions = ('On the planted wave on gray, which camera-counted wave took longer between right-wrist crossings? Compare the two intervals.',
                 'Show me the second one. When were its two camera crossings?')
    prefix, interval, start, numbers = 'planted-gray-flow-wave-', '1.72,3.76', 1.72, ('0.92','1.1')

with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=shutil.which('chromium'),args=['--no-sandbox'])
    page = browser.new_page()
    page.goto('https://arpa.net.ai/dancecoach/6/',wait_until='domcontentloaded')
    turns = []
    for index,question in enumerate(questions):
        page.locator('#question').fill(question)
        with page.expect_response(lambda r: r.url.endswith('/lab-chat'),timeout=60000) as response:
            page.locator('form button').click()
        answer = response.value.json()
        ids = [e['id'] for e in answer['events']]
        assert prefix+'2' in ids, answer
        if index==0:
            assert prefix+'1' in ids and all(n in answer['answer'] for n in numbers),answer
        elif flow:
            assert all(n in answer['answer'] for n in ('2.64','3.74')),answer
        turns.append(dict(question=question,answer=answer['answer'],ids=ids))
    article = page.locator('#history article').last
    article.locator(f'a[href$="#t={interval}"]').click()
    video = article.locator('video')
    video.evaluate("v => v.readyState >= 2 && !v.seeking ? true : new Promise(resolve => v.addEventListener('seeked', resolve, {once:true}))")
    seek = video.evaluate('v=>v.currentTime')
    assert abs(seek-start)<.02
    evidence = dict(turns=turns,seek_s=seek)
    print(evidence)
    Path(__file__).with_name('flow-followup-browser.json' if flow else 'wave-followup-browser.json').write_text(json.dumps(evidence,indent=2)+'\n')
    browser.close()
