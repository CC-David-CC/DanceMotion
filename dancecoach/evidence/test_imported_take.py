"""Import a public video on the capture page and discuss it in a separate laptop session."""
import hashlib
import json
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory

from playwright.sync_api import expect, sync_playwright

here = Path(__file__).resolve().parent
clip = here.parent/'site/9/jacks.mp4'
digest = hashlib.sha256(clip.read_bytes()).hexdigest()
site = 'https://arpa.net.ai/dancecoach'
with TemporaryDirectory(dir=here) as tmp, sync_playwright() as p:
    browser = p.chromium.launch(executable_path=which('chromium'), downloads_path=tmp, args=['--no-sandbox'])
    phone = browser.new_page(viewport={'width':390,'height':844},is_mobile=True,has_touch=True)
    phone.goto(site+'/3/')
    picker = phone.locator('#import-video')
    expect(picker).to_be_enabled()
    picker.set_input_files(dict(name='bad.mp4',mimeType='video/mp4',buffer=b'broken'))
    expect(phone.locator('p[role=status]').first).to_contain_text('could not open')
    expect(phone.locator('#submit')).to_be_disabled()
    picker.set_input_files(clip)
    expect(phone.locator('#keep')).to_be_enabled()
    phone.locator('video').first.evaluate('v=>v.play()')
    phone.locator('#keep').click()
    expect(phone.locator('p[role=status]').first).to_contain_text('Draft saved')
    phone.reload()
    expect(phone.locator('p[role=status]').first).to_contain_text('Draft saved')
    expect(phone.locator('#private-status')).to_have_text('0 private submissions.')
    with phone.expect_download() as download:
        phone.locator('#save-video').click()
    copy=Path(tmp)/'export.mp4'
    download.value.save_as(copy)
    assert hashlib.sha256(copy.read_bytes()).hexdigest()==digest
    phone.locator('#submit').click()
    expect(phone.locator('#private-status')).to_contain_text('Private submission verified')
    row = phone.locator('#takes li')
    path = row.get_by_text('Discuss this take').get_attribute('href')
    take_url = site+'/private/takes/'+path.split('take=')[1]
    try:
        upload = phone.request.get(take_url)
        assert upload.ok and hashlib.sha256(upload.body()).hexdigest()==digest
        row.get_by_text('Discuss this take').click()
        phone.locator('#analyze').click()
        expect(phone.locator('p[role=status]').first).to_contain_text('frames analyzed', timeout=300000)
        phone.goto(site+'/3/')
        row.get_by_text('Create laptop review link').click()
        link = row.locator('input')
        expect(link).to_be_visible()
        laptop = browser.new_page()
        laptop.goto(link.input_value())
        expect(laptop.locator('p[role=status]').first).to_contain_text('frames analyzed')
        question='How many completed left wrist raises in my take? Show the second one.'
        laptop.locator('#chat textarea').fill(question)
        laptop.locator('#chat button').click()
        replay=laptop.get_by_role('button',name='Replay left raise 2',exact=True)
        expect(replay).to_be_visible(timeout=60000)
        observations=phone.request.get(take_url+'/observations')
        events=json.loads(observations.text().splitlines()[0])['raise_analysis']['events']
        left=[e for e in events if e['side']=='left']
        assert len(left)==3
        replay.click()
        for _ in range(60):
            played=laptop.locator('video').evaluate('v=>v.paused && v.currentTime')
            if played and abs(played-left[1]['end_s'])<.02:break
            laptop.wait_for_timeout(100)
        else:raise AssertionError('Citation playback did not stop at the second raise')
        result=dict(fixture='site/9/jacks.mp4',source_sha256=digest,invalid_import_rejected=True,
                    kept_reloaded_download_identical=True,private_submission_identical=True,
                    question=question,answer=laptop.locator('#dialog article p').first.inner_text(),
                    separate_laptop_profile=True,left_raises=len(left),citation_start_s=left[1]['start_s'],
                    replay_end_s=played)
        followup='Was that second left wrist raise higher than the first? Compare them in percentage points of image height and show both.'
        laptop.locator('#chat textarea').fill(followup)
        laptop.locator('#chat button').click()
        replies=laptop.locator('#dialog article')
        expect(replies).to_have_count(2,timeout=60000)
        comparison=replies.last.inner_text()
        event=left[1]
        grid=event['difference_from_previous_same_side_percentage_points']
        shifted=event['shifted_difference_from_previous_percentage_points']
        assert grid*shifted<0
        assert all(str(abs(value)) in comparison for value in (grid,shifted)),comparison
        main_answer=replies.last.locator('p').first.inner_text()
        assert main_answer.startswith('Which raise peaked higher is uncertain.'),main_answer
        assert all(str(abs(value)) in main_answer for value in (grid,shifted))
        for i in (0,1):
            button=replies.last.get_by_role('button',name='Replay left raise '+str(i+1),exact=True)
            button.click()
            for _ in range(60):
                end=laptop.locator('video').evaluate('v=>v.paused && v.currentTime')
                if end and abs(end-left[i]['end_s'])<.02:break
                laptop.wait_for_timeout(100)
            else:raise AssertionError('Comparison citation missed its interval')
        result.update(followup=followup,comparison=comparison,original_grid_difference_pp=grid,
                      shifted_grid_difference_pp=shifted,both_comparison_citations_replayed=True)
    finally:
        response=phone.request.delete(take_url)
        assert response.ok and phone.request.get(take_url+'/observations').status==404
    result['test_submission_and_results_deleted']=True
    (here/'imported-take-browser.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
    browser.close()
