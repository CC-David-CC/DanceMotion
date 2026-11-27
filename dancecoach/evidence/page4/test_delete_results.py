"""Delete only a fresh synthetic submission from its deployed owner results page."""
import hashlib
import json
from pathlib import Path
import shutil
from playwright.sync_api import expect,sync_playwright

here=Path(__file__).resolve().parent
media=(here.parents[1]/'site/1/phrase-v2.mp4').read_bytes()
base='https://arpa.net.ai/dancecoach'
api=base+'/private/takes'
with sync_playwright() as pw:
    b=pw.chromium.launch(executable_path=shutil.which('chromium'),args=['--no-sandbox'])
    owner=b.new_context();viewer=b.new_context()
    response=owner.request.post(api,data=media,headers={'Origin':'https://arpa.net.ai','Content-Type':'video/mp4',
                                                      'X-Content-SHA256':hashlib.sha256(media).hexdigest()})
    assert response.ok
    take=response.json()['id'];url=api+'/'+take
    try:
        page=owner.new_page()
        page.goto(base+'/4/#take='+take)
        page.locator('#analyze').click()
        expect(page.locator('#frame')).to_be_visible(timeout=150000)
        assert owner.request.get(url+'/observations').ok
        token=owner.request.post(url+'/review-link').json()['ticket']
        laptop=viewer.new_page()
        laptop.goto(base+'/4/#take='+take+'&ticket='+token)
        expect(laptop.locator('#frame')).to_be_visible()
        expect(laptop.locator('#delete-take')).to_be_hidden()
        page.once('dialog',lambda d:d.dismiss())
        page.locator('#delete-take').click()
        assert owner.request.get(url+'/observations').ok
        page.once('dialog',lambda d:d.accept())
        page.locator('#delete-take').click()
        expect(page.locator('main > [role=status]')).to_contain_text('Submit a recording on Page 3')
        assert owner.request.get(api).json()==[]
        checks={name:client.request.get(url+suffix).status for name,client,suffix in [
            ('owner_media',owner,''),('owner_results',owner,'/observations'),
            ('reviewer_media',viewer,''),('reviewer_results',viewer,'/observations')]}
        assert all(s in (401,403,404) for s in checks.values()),checks
        (here/'delete-results.json').write_text(json.dumps(dict(fixture='phrase-v2.mp4',analysis_ready=True,
            cancellation_preserved_take=True,reviewer_control_hidden=True,after_deletion=checks),indent=2)+'\n')
    finally:
        owner.request.delete(url)
