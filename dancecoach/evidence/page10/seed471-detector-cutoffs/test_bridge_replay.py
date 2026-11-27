"""Exercise the deployed replay on a phone-sized browser and verify the drawn dropout."""
from pathlib import Path
import json
import shutil
import time
from playwright.sync_api import sync_playwright

def until(check):
    deadline=time.monotonic()+15
    while time.monotonic()<deadline:
        if check():return
        time.sleep(.05)
    raise AssertionError('Video did not reach the expected state')

with sync_playwright() as p:
    browser=p.chromium.launch(executable_path=shutil.which('chromium'),args=['--no-sandbox'])
    page=browser.new_page(viewport=dict(width=390,height=844))
    page.goto('https://arpa.net.ai/dancecoach/10/#wrist-bridge')
    video=page.locator('#wrist-bridge video')
    until(lambda:video.evaluate('v=>v.readyState>=2'))
    assert abs(video.evaluate('v=>v.duration')-27/5)<.001
    assert video.evaluate('v=>v.getBoundingClientRect().width<=innerWidth')
    result=[]
    for frame in [18,22]:
        page.locator(f'[data-frame="{frame}"]').click()
        until(lambda:video.evaluate(f'v=>v.paused && !v.seeking && Math.floor(v.currentTime*5)==={frame}'))
        rgb=video.evaluate("""v=>{const canvas=document.createElement('canvas');
          canvas.width=v.videoWidth; canvas.height=v.videoHeight;const c=canvas.getContext('2d');
          c.drawImage(v,0,0);return [...c.getImageData(330,60,1,1).data].slice(0,3);}""")
        assert (max(rgb)<80)==(frame==18),rgb
        result.append(dict(frame=frame,time_s=video.evaluate('v=>v.currentTime'),oblique_background_rgb=rgb))
    video.evaluate('v=>v.play()')
    until(lambda:video.evaluate('v=>!v.paused && v.currentTime<1'))
    Path(__file__).with_name('bridge-replay-browser.json').write_text(json.dumps(dict(viewport_width=390,looped=True,inspected=result),indent=2)+'\n')
