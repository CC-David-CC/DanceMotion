"""Follow model and reference citations from the real lab chat at phone width."""
from pathlib import Path
import json
import shutil
from playwright.sync_api import expect,sync_playwright

with sync_playwright() as pw:
    browser=pw.chromium.launch(executable_path=shutil.which('chromium'),args=['--no-sandbox'])
    page=browser.new_page(viewport=dict(width=390,height=844))
    page.goto('https://arpa.net.ai/dancecoach/6/wrist-hold/equal/')
    page.get_by_role('link',name='Ask about the equal-duration').click()
    evidence=[]
    for turn in range(2):
        if turn:
            page.locator('#question').fill('Which original window did the simulation reference select at those same camera times? Show its three samples.')
        page.locator('form button').click()
        articles=page.locator('#history article')
        expect(articles).to_have_count(turn+1,timeout=120000)
        article=articles.last
        answer=article.locator('p').first.inner_text()
        print(answer,flush=True)
        targets={'original-learned':(2.42,2.82),'retry-learned':(1.22,1.62)} if not turn else {'original-sampled_reference':(3.22,3.62)}
        if not turn: assert '0.084' in answer and ('lower' in answer.lower() or 'decreas' in answer.lower()),answer
        citations=[]
        for key,(start,end) in targets.items():
            article.locator(f'a[href*="window={key}"]').click()
            expect(page.locator('#window')).to_have_value(key)
            expect(page.locator('#frames h2')).to_contain_text(f'{start:.2f}–{end:.2f} s')
            page.wait_for_function("document.querySelectorAll('#frames img').length===3 && [...document.querySelectorAll('#frames img')].every(i=>i.naturalWidth===960)")
            stamps=page.locator('figcaption').all_text_contents()
            assert stamps==[f'{start+i*.2:.2f} s' for i in range(3)]
            citations.append(dict(url=page.url,timestamps=stamps))
            page.go_back()
        evidence.append(dict(answer=answer,citations=citations))
    Path(__file__).with_name('equal-hold-chat.json').write_text(json.dumps(evidence,indent=2)+'\n')
