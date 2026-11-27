"""Public room test with two emulated phones showing the same prerecorded exercise."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from playwright.sync_api import expect,sync_playwright

here=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory(dir=here) as tmp,sync_playwright() as pw:
    feed=Path(tmp)/'slow.y4m'
    subprocess.run(['ffmpeg','-v','error','-t','3','-i',str(here.parents[1]/'fixtures/jumping-jacks/Jumping_jacks_and_burpees.webm'),
        '-vf','setpts=4*PTS,fps=10,scale=480:360,format=yuv420p','-threads','2',str(feed)],check=True)
    browser=pw.chromium.launch(executable_path=shutil.which('chromium'),args=['--no-sandbox','--use-fake-ui-for-media-stream',
        '--use-fake-device-for-media-stream','--use-file-for-fake-video-capture='+str(feed)])
    laptop=browser.new_page()
    laptop.goto('https://arpa.net.ai/dancecoach/9/live/?marked=1')
    laptop.locator('#pose').check()
    laptop.locator('#create').click()
    try:
        expect(laptop.locator('#views a')).to_have_count(2)
        for link in laptop.locator('#views a').all():
            phone=browser.new_page()
            phone.goto(link.get_attribute('href'))
            phone.locator('#start').click()
        labels=laptop.locator('#views > section > p:first-of-type')
        for label in labels.all():expect(label).to_contain_text('visible arm landmarks',timeout=40000)
        laptop.locator('#begin-original').click()
        laptop.wait_for_timeout(13500)
        laptop.locator('#end-interval').click()
        expect(laptop.locator('#play-original')).to_be_enabled()
        laptop.locator('#raise-window summary').click()
        laptop.locator('#find-raises').click()
        panel=laptop.locator('#raise-window-results')
        report=dict(cameras=panel.locator('p').all_inner_texts(),ranges=panel.locator('button').all_inner_texts())
        print(report,flush=True)
        marked=panel.get_by_role('button',name='peak inside marked original').first
        marked.click(timeout=4000)
        expect(laptop.locator('#interval-caption')).to_contain_text('Detected raise')
        expect(laptop.locator('#interval-caption')).to_contain_text('shoulder')
        expect(laptop.locator('#interval-other')).to_be_visible(timeout=5000)
        report.update(primary=laptop.locator('#interval-caption').inner_text(),companion=laptop.locator('#interval-other figcaption').inner_text(),source='Two virtual camera streams of the same licensed jumping-jack footage at quarter speed')
        (here/'window-raises-browser.json').write_text(json.dumps(report,indent=2)+'\n')
        print(report)
    finally:
        laptop.locator('#close').click()
        browser.close()
