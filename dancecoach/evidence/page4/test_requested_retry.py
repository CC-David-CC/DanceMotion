"""Two private uploads of separate excerpts, two independent laptop review grants."""
import hashlib
import json
from pathlib import Path
from shutil import which
import subprocess
from tempfile import TemporaryDirectory
from playwright.sync_api import expect,sync_playwright

here=Path(__file__).resolve().parent
site='https://arpa.net.ai/dancecoach'
api=site+'/private/takes'
fixture=here.parents[1]/'site/9/jacks.mp4'
with TemporaryDirectory() as tmp,sync_playwright() as pw:
    second=Path(tmp)/'retry.mp4'
    subprocess.run(['ffmpeg','-v','error','-i',str(fixture),'-ss','0.85','-t','2.14','-an','-c:v','libx264','-threads','1',str(second)],check=True)
    browser=pw.chromium.launch(executable_path=which('chromium'),args=['--no-sandbox'])
    owner=browser.new_page()
    laptop=browser.new_page()
    uploads=[]
    try:
        links=[]
        for file in [fixture,second]:
            data=file.read_bytes()
            uploaded=owner.request.post(api,data=data,headers={'Origin':'https://arpa.net.ai','Content-Type':'video/mp4','X-Content-SHA256':hashlib.sha256(data).hexdigest()})
            assert uploaded.ok,uploaded.status
            take=uploaded.json()['id'];uploads.append(take)
            owner.goto(site+'/4/#take='+take)
            owner.locator('#analyze').click()
            expect(owner.locator('p[role=status]').first).to_contain_text('frames analyzed',timeout=240000)
            owner.goto(site+'/3/')
            row=owner.locator('#takes li').filter(has_text=take[:8])
            row.get_by_text('Create laptop review link').click()
            expect(row.locator('input')).to_be_visible()
            links.append(row.locator('input').input_value())
        laptop.goto(links[0])
        expect(laptop.locator('#raise-request')).to_be_visible()
        laptop.locator('#raise-request summary').click()
        laptop.locator('#baseline-raise').select_option('left-raise-1')
        laptop.locator('#raise-minimum').fill('2')
        laptop.locator('#pin-raise').click()
        expect(laptop.locator('#raise-goal')).to_contain_text('at least 2')
        assert laptop.request.get(api+'/'+uploads[1]+'/raises').status in (401,404)
        laptop.goto(links[1])
        expect(laptop.locator('#raise-request')).to_be_visible()
        laptop.locator('#raise-request summary').click()
        expect(laptop.locator('#raise-goal')).to_contain_text('original raise 1')
        laptop.locator('#retry-raise').select_option('left-raise-1')
        def ask(text):
            count=laptop.locator('#raise-answers article').count()
            laptop.locator('#raise-question textarea').fill(text)
            laptop.locator('#raise-question button').click()
            articles=laptop.locator('#raise-answers article')
            expect(articles).to_have_count(count+1,timeout=60000)
            return articles.last
        pending=ask('Did I make the requested change?')
        expect(pending.locator('p')).to_contain_text('uncertain until you confirm')
        laptop.locator('#raise-comparable').check()
        answer=ask('Did the retry meet the change I requested?')
        text=answer.locator('p').inner_text()
        assert 'Retry minus original was' in text and 'at least 2' in text,text
        replays=[]
        records=[]
        for role,take in zip(['Original','Retry'],uploads):
            record=next(e for e in laptop.request.get(api+'/'+take+'/raises').json()['events'] if e['id']=='left-raise-1')
            records.append(record)
            figure=answer.locator('figure').filter(has_text=role+' · take')
            figure.get_by_role('button').click()
            v=figure.locator('video')
            expect(v).to_have_attribute('src','/dancecoach/private/takes/'+take)
            for _ in range(60):
                end=v.evaluate('v=>v.paused && v.currentTime')
                if end and abs(end-record['end_s'])<.02:break
                laptop.wait_for_timeout(100)
            else:raise AssertionError('Interval did not stop at cited end')
            replays.append(dict(role=role,start_s=record['start_s'],end_s=end))
        deltas=[round(records[1][k]-records[0][k],2) for k in ['peak_percent_image_height','shifted_peak_percent_image_height']]
        assert all(f'{d:+.2f}' in text for d in deltas)
        verdict='fall short' if max(deltas)+.01<2 else 'meet the requested' if min(deltas)-.01>=2 else 'uncertain'
        assert verdict in text
        trend=ask('Leaving the minimum aside, was the retry wrist any higher at all?')
        trend_answer=trend.locator('p').inner_text()
        assert 'direction of the change is uncertain' in trend_answer and 'fall short' not in trend_answer,trend_answer
        correction=ask('What about my right wrist instead?')
        expect(correction.locator('p')).to_contain_text('saved request is for the left wrist')
        physical=ask('How many centimeters higher off the floor was the wrist?')
        expect(physical.locator('p')).to_contain_text('image coordinates')
        expect(physical.locator('figure')).to_have_count(0)
        follow=ask('Show me just the original one.')
        expect(follow.locator('figure')).to_have_count(1)
        expect(follow.get_by_role('button')).to_have_text('Replay original')
        retry_url=laptop.url
        laptop.locator('#raise-goal a').click()
        expect(laptop.locator('#take')).to_have_value(uploads[0])
        laptop.locator('#raise-request summary').click()
        laptop.locator('#baseline-raise').select_option('right-raise-1')
        laptop.locator('#raise-minimum').fill('1')
        laptop.locator('#raise-direction').select_option('lower')
        laptop.locator('#pin-raise').click()
        laptop.goto(retry_url)
        expect(laptop.locator('#take')).to_have_value(uploads[1])
        laptop.locator('#raise-request summary').click()
        expect(laptop.locator('#raise-goal')).to_contain_text('right wrist peak at least 1')
        expect(laptop.locator('#raise-comparable')).not_to_be_checked()
        changed=ask('Remind me what change I asked for.')
        changed_goal=changed.locator('p').inner_text()
        assert 'right wrist' in changed_goal and 'lower' in changed_goal and 'left' not in changed_goal,changed_goal
        assert owner.request.delete(api+'/'+uploads[0]+'/review-link').ok
        laptop.locator('#raise-question textarea').fill('Did I achieve it?')
        laptop.locator('#raise-question button').click()
        expect(laptop.locator('#raise-message')).to_contain_text('unavailable',timeout=60000)
        expect(laptop.locator('#raise-answers video')).to_have_count(0)
        proof=dict(fixtures=['Public jumping-jack excerpt','Same source beginning at 0.85 s'],separate_private_takes=True,
                   original_grant_denied_retry=True,unconfirmed_setup_abstained=True,remembered_request_pp=2,
                   answer=text,trend_answer=trend_answer,other_wrist_requires_new_original=True,metric_height_withheld=True,independent_deltas_pp=deltas,replays=replays,followup='original only',corrected_request=changed_goal,
                   revoked_original_prevented_next_comparison=True)
    finally:
        for take in uploads:assert owner.request.delete(api+'/'+take).ok
        browser.close()
    (here/'requested-retry-browser.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(proof)
