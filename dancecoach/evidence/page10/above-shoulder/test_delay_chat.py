"""Ask the deployed coach before and after the second image arrives, and follow its citations."""
import json
from pathlib import Path
import shutil
from playwright.sync_api import expect,sync_playwright

with sync_playwright() as pw:
    b=pw.chromium.launch(executable_path=shutil.which('chromium'),args=['--no-sandbox'])
    page=b.new_page(viewport={'width':390,'height':844})
    page.goto('https://arpa.net.ai/dancecoach/6/wrist-hold/equal/delay/')
    page.locator('#change').click()
    def ask(question):
        before=page.locator('#answers article').count()
        page.locator('#chat textarea').fill(question)
        page.locator('#chat button').click()
        expect(page.locator('#answers article')).to_have_count(before+1,timeout=45000)
        return page.locator('#answers article').first
    first=ask('Has the second view arrived yet?')
    initial=first.locator('p').inner_text()
    assert not first.get_by_role('button',name='Inspect delivery').count()
    page.locator('#advance').click()
    revised=ask('Compare the wrist height estimates before and after the second camera arrived.')
    comparison=revised.locator('p').inner_text()
    assert '0.135' in comparison and '0.025' in comparison,comparison
    revised.get_by_role('button',name='Inspect capture').click()
    expect(page.locator('#second')).to_have_text('Awaiting matching frame')
    revised.get_by_role('button',name='Inspect delivery').click()
    expect(page.locator('#decision')).to_contain_text('0.025')
    page.locator('#drop').click()
    page.locator('#advance').click()
    missing=ask('What did the second camera contribute to this wrist estimate?')
    dropped=missing.locator('p').inner_text()
    assert 'drop' in dropped.lower() or 'missing' in dropped.lower(),dropped
    Path(__file__).with_name('delay-chat.json').write_text(json.dumps(dict(before_delivery=initial,
        comparison=comparison,dropped=dropped,capture_and_delivery_citations_verified=True),indent=2)+'\n')
