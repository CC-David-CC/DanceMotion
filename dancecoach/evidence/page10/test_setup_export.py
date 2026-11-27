"""Exercise the room creator, selective export and criterion matching in deployed review."""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from playwright.sync_api import expect, sync_playwright

here=Path(__file__).resolve().parent
with TemporaryDirectory(dir=Path.home()) as downloads, sync_playwright() as pw:
    browser=pw.chromium.launch(downloads_path=downloads, executable_path=shutil.which('chromium'),args=['--no-sandbox'])
    page=browser.new_page()
    page.goto('https://arpa.net.ai/dancecoach/10/')
    values=dict(phrase='Raise left wrist on the second count.',timing_cue='Second count',
                minimum='0.12',uncertainty='0.02',sample_error='0.03',basis='Scripted bound for export check.')
    for name, value in values.items():
        page.locator(f'[name="{name}"]').fill(value)
    page.locator('#setup button').click()
    page.wait_for_url('**/9/live/?rehearsal=1',wait_until='load')
    page.locator('#create').click()
    try:
        expect(page.locator('#close')).to_be_visible(timeout=8000)
    except AssertionError:
        print(page.locator('[role=status]').first.inner_text(),flush=True)
        raise
    reports=[]
    try:
        for consent in (False,True):
            page.locator('#include-transcript').set_checked(consent)
            with page.expect_download() as result:
                page.locator('#download-timing').click()
            report=json.loads(result.value.path().read_text())
            plan=report['rehearsal_criterion']
            assert plan['minimum']==.12 and plan['uncertainty']==.02 and plan['sample_error']==.03
            for key in ('phrase','timing_cue','basis'):
                if consent: assert plan[key]==values[key]
                else: assert key not in plan
            reports.append(report)
    finally:
        page.locator('#close').click()
        expect(page.locator('#create')).to_be_enabled()

    page.goto('https://arpa.net.ai/dancecoach/10/review/')
    def load(field,obj):
        page.locator('#'+field).set_input_files(dict(name=field+'.json',mimeType='application/json',buffer=json.dumps(obj).encode()))
    for report in reports:
        load('timing',report)
        expect(page.get_by_text('Raise the left wrist by at least 0.12 projected arm lengths.')).to_be_visible()
        expect(page.get_by_text(values['basis'],exact=True)).to_have_count(int('basis' in report['rehearsal_criterion']))
    timing,_,teacher,*_=json.loads((here.parents[1]/'site/10/review/simulated-identity-review.json').read_text())
    timing['rehearsal_criterion']={k:teacher['criterion'][k] for k in ('side','minimum','unit','uncertainty')}
    load('timing',timing)
    load('teacher',teacher)
    expect(page.locator('#status')).to_contain_text('Saved answer and citations loaded')
    teacher['criterion']['minimum']+=.01
    load('teacher',teacher)
    expect(page.locator('#status')).to_contain_text('differs from the wrist criterion')
    assert not page.locator('#results').inner_text()
    evidence=dict(producer='Deployed Chromium, public room setup with scripted criterion, no camera frames',
                  default_fields=list(reports[0]['rehearsal_criterion']),opt_in_fields=list(reports[1]['rehearsal_criterion']),
                  matching_review_loaded=True,changed_minimum_rejected=True)
    (here/'setup-export-browser.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print(evidence)
