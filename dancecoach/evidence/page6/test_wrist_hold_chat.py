"""Open both citations from the deployed coach and inspect the corresponding samples."""
import json
import shutil
from pathlib import Path

from playwright.sync_api import sync_playwright, expect

with sync_playwright() as pw:
    browser=pw.chromium.launch(executable_path=shutil.which('chromium'),args=['--no-sandbox'])
    page=browser.new_page(viewport=dict(width=390,height=844))
    page.goto('https://arpa.net.ai/dancecoach/6/wrist-hold/')
    page.get_by_role('link',name='Ask the coach').click()
    page.locator('form button').click()
    article=page.locator('#history article').last
    expect(article).to_be_visible(timeout=120000)
    answer=article.locator('p').first.inner_text()
    print(answer,flush=True)
    assert '3.82' in answer and any(s in answer.lower() for s in ('cannot','unclear','uncertain','unable','can’t',"can't",'inconclusive','could not'))
    citations={}
    for take,sample in [('original',6),('retry',3)]:
        link=article.locator(f'a[href*="take={take}"]')
        link.click()
        expect(page.locator('#take')).to_have_value(take)
        expect(page.locator('#sample')).to_have_value(str(sample))
        expect(page.locator('#reading')).to_contain_text('3.82 s' if take=='original' else '0.88 s')
        page.wait_for_function("document.querySelector('#views').naturalWidth===960")
        citations[take]=dict(url=page.url,reading=page.locator('#reading').inner_text())
        page.go_back()
    Path(__file__).with_name('wrist-hold-chat.json').write_text(json.dumps(dict(answer=answer,citations=citations),indent=2)+'\n')
