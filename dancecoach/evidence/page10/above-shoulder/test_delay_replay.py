"""Verify the deployed delayed-view replay at phone width."""
from pathlib import Path
import json
import shutil
from playwright.sync_api import expect,sync_playwright

with sync_playwright() as pw:
    browser=pw.chromium.launch(executable_path=shutil.which('chromium'),args=['--no-sandbox'])
    page=browser.new_page(viewport={'width':390,'height':844})
    page.goto('https://arpa.net.ai/dancecoach/6/wrist-hold/equal/delay/')
    page.locator('#change').click()
    expect(page.locator('#first')).to_contain_text('below shoulder')
    expect(page.locator('#second')).to_have_text('Awaiting matching frame')
    page.locator('#advance').click()
    expect(page.locator('#decision')).to_contain_text('above shoulder')
    page.locator('#reference summary').click()
    caption=page.locator('#reference p').inner_text()
    for locator in ('#front','#second img'):
        page.locator(locator).evaluate('img=>img.decode()')
    tick=int(page.locator('#tick').input_value())
    published=Path(__file__).resolve().parents[3]/'site/6/wrist-hold/equal/delay'
    for mode,prefix in [('fitted','fitted-'),('original',''),('fitted','fitted-')]:
        page.locator('#skin').select_option(mode)
        data=json.loads((published/('fitted-wrists.json' if prefix else 'frames.json')).read_text())[tick]
        for key,selector in [('single','#first'),('paired','#decision')]:
            value=data[key]
            expected=f"{abs(value):.3f} projected arm lengths {'below' if value<0 else 'above'} shoulder"
            expect(page.locator(selector)).to_contain_text(expected)
        for selector,view in [('#front','front'),('#second img','orbit')]:
            img=page.locator(selector)
            img.evaluate('img=>img.decode()')
            assert img.get_attribute('src')==f'{prefix}{view}-{tick}.webp'
    changed=dict(capture=page.locator('#capture').inner_text(),initial=page.locator('#first').inner_text(),
                 revised=page.locator('#decision').inner_text(),reference=caption)
    page.locator('#drop').click()
    expect(page.locator('#second')).to_have_text('Awaiting matching frame')
    page.locator('#advance').click()
    expect(page.locator('#decision')).to_contain_text('camera 1 estimate stands')
    expect(page.locator('#second img')).to_have_count(0)
    dropped=page.locator('#capture').inner_text()
    page.locator('#advance').click()
    expect(page.locator('#second')).to_have_text('Awaiting matching frame')
    assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
    Path(__file__).with_name('delay-browser.json').write_text(json.dumps(dict(changed=changed,dropped=dropped,
        verified_phone_width=390),indent=2)+'\n')
