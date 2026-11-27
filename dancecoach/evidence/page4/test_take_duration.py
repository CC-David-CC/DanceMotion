"""Check the public upload-to-chat path against the submitted clip's actual pose samples."""
import hashlib
import json
from pathlib import Path
import shutil
from playwright.sync_api import expect,sync_playwright

here=Path(__file__).resolve().parent
media=(here.parents[1]/'site/9/jacks.mp4').read_bytes()
base='https://arpa.net.ai/dancecoach'
with sync_playwright() as pw:
    browser=pw.chromium.launch(executable_path=shutil.which('chromium'),args=['--no-sandbox'])
    context=browser.new_context()
    api=context.request
    response=api.post(base+'/private/takes',data=media,headers={'Origin':'https://arpa.net.ai',
        'Content-Type':'video/mp4','X-Content-Sha256':hashlib.sha256(media).hexdigest()})
    assert response.ok
    id=response.json()['id']
    url=base+'/private/takes/'+id
    try:
        page=context.new_page()
        page.goto(base+'/4/#take='+id)
        page.locator('#analyze').click()
        expect(page.locator('#frame')).to_be_visible(timeout=180000)
        rows=[json.loads(line) for line in api.get(url+'/observations').text().splitlines()]
        spans=[]
        for r in rows:
            if 'pose_sample' not in r:continue
            pts=r['pose_sample']['points']
            if all(k in pts for k in ('left_wrist','left_shoulder')) and pts['left_wrist'][1]<pts['left_shoulder'][1]:
                if not spans or r['time_s']-spans[-1][-1]['time_s']>.15:spans.append([])
                spans[-1].append(r)
        span=max((s for s in spans if len(s)>=3),key=lambda s:s[-1]['time_s']-s[0]['time_s'])
        end=span[-1]['time_s'];duration=end-span[0]['time_s']
        page.locator('#chat textarea').fill('What was the longest sampled time my left wrist stayed above my shoulder? Give the duration and replay it.')
        with page.expect_response(lambda r:r.url.endswith('/chat')) as response:
            page.locator('#chat button').click()
        reply=response.value.json()
        event=next(e for e in reply['events'] if e.get('kind')=='above_shoulder')
        assert abs(event['duration_s']-duration)<1e-6 and event['end_s']==end
        page.get_by_role('button',name='Replay left wrist above shoulder').click()
        page.wait_for_function('(t)=>document.querySelector("video").paused && Math.abs(document.querySelector("video").currentTime-t)<.02',arg=end)
        (here/'take-duration.json').write_text(json.dumps(dict(fixture='public exercise excerpt',answer=reply['answer'],event=event,
            replay_stop_s=end),indent=2)+'\n')
    finally:
        assert api.delete(url).ok
