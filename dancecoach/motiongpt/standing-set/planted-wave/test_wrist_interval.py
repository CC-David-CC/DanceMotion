from playwright.sync_api import sync_playwright, expect
from pathlib import Path
import json
import shutil

with sync_playwright() as p:
    b=p.chromium.launch(executable_path=shutil.which('chromium'),args=['--no-sandbox'])
    page=b.new_page()
    page.goto('https://arpa.net.ai/dancecoach/6/',wait_until='domcontentloaded')
    q='During the planted wave on black, what was the longest gap with no left wrist measurement? Show me that interval.'
    page.locator('#question').fill(q)
    page.locator('form button').click()
    link=page.locator('#history a[href*="planted-wave-wrist-intervals.mp4#t=4.1,5.36"]').last
    link.click(timeout=45000)
    replay=page.locator('#history video').last
    replay.evaluate("v => v.readyState >= 2 && !v.seeking ? true : new Promise(resolve => v.addEventListener('seeked', resolve, {once:true}))")
    assert abs(replay.evaluate('v=>v.currentTime')-4.1)<.03
    result=dict(question=q,answer=page.locator('#history article p').last.inner_text(),href=link.get_attribute('href'),
                seek_s=replay.evaluate('v=>v.currentTime'),duration_s=replay.evaluate('v=>v.duration'))
    Path(__file__).with_name('wrist-interval-browser.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
    b.close()
