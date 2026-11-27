"""Verify frame-aware questions, follow-up memory and seekable citations on the deployed replay."""
import json
from pathlib import Path
import shutil
from playwright.sync_api import expect, sync_playwright

with sync_playwright() as p:
    b=p.chromium.launch(executable_path=shutil.which('chromium'),args=['--no-sandbox'])
    page=b.new_page(viewport=dict(width=390,height=844))
    page.goto('https://arpa.net.ai/dancecoach/10/#wrist-bridge')
    page.locator('[data-frame="18"]').click()
    def ask(question,turn):
        page.locator('#bridge-chat textarea').fill(question)
        page.locator('#bridge-chat button').click()
        article=page.locator('#bridge-history article').nth(turn)
        expect(article).to_be_visible(timeout=60000)
        return article
    first=ask('Which camera is missing here, and which one can still follow the right wrist?',0)
    first_answer=first.locator('p').inner_text()
    assert all(k in first_answer.lower() for k in ['front','oblique'])
    first.get_by_role('button',name='Inspect frames 18–21').click()
    assert abs(page.locator('#wrist-bridge video').evaluate('v=>v.currentTime')-3.7)<.02
    page.reload()
    expect(page.locator('#bridge-history strong')).to_contain_text('viewed frame 18')
    second=ask('When did that missing view recover the same hand? Show me the first frame.',1)
    answer=second.locator('p').inner_text()
    assert '22' in answer and 'oblique' in answer.lower(),answer
    second.get_by_role('button',name='Inspect frame 22',exact=True).click()
    assert abs(page.locator('#wrist-bridge video').evaluate('v=>v.currentTime')-4.5)<.02
    result=dict(first=first_answer,followup=answer,reloaded=True,cited_frames=[18,22])
    Path(__file__).with_name('bridge-chat-browser.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
