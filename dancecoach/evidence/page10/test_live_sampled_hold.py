"""Exercise phone-timed and missing wrist samples through the deployed live-room controls."""
import json
from pathlib import Path
import shutil

from playwright.sync_api import expect,sync_playwright

with sync_playwright() as pw:
    b=pw.chromium.launch(executable_path=shutil.which('chromium'),args=['--no-sandbox'])
    page=b.new_page()
    page.goto('https://arpa.net.ai/dancecoach/9/live/')
    page.locator('#pose').check()
    page.locator('#create').click()
    expect(page.locator('#discussion')).to_be_visible()
    page.locator('#phrases > summary').click()
    def take(name,first,heights):
        page.locator('#begin-'+name).click()
        page.evaluate("""async ([first,heights])=>{
          const {collectInterval}=await import('./intervals.js');
          const canvas=document.createElement('canvas');canvas.width=canvas.height=160;
          const blob=await new Promise(r=>canvas.toBlob(r,'image/jpeg'));
          const start=performance.now();
          for(const [i,h] of heights.entries()){
            const at=start+i*200;
            await new Promise(r=>setTimeout(r,Math.max(0,at-performance.now()+3)));
            const points=h===null?{}:{left_shoulder:[.5,.5],left_wrist:[.5,.5-h]};
            collectInterval(1,first+i,blob,{points},performance.now(),160,160,at,0,null,
              {draw_ms:10000+first*200+i*200,clock_error_ms:0,camera_source:'fixture'});
          }
        }""",[first,heights])
        page.locator('#end-interval').click()
        expect(page.locator('#begin-original')).to_be_enabled()
    try:
        take('original',1,[0,.2,.3,.2,0])
        take('retry',6,[.3,.1,.1,.3])
        panel=page.locator('#sampled-holds')
        panel.locator('summary').click()
        expect(panel).to_contain_text('0.400 s · minimum 20.00 %')
        expect(panel).to_contain_text('0.400 s · minimum 10.00 %')
        windows=[]
        for name,end in [('original',4),('retry',8)]:
            button=panel.get_by_role('button',name='Replay '+name)
            windows.append(button.inner_text())
            button.click()
            expect(page.locator('#interval-caption')).to_contain_text(f'{name} · camera 1 · frame {end} ·')
        take('retry',10,[.3,None,.3,.3])
        panel.locator('summary').click()
        expect(panel).to_contain_text('retry · insufficient consecutive timed wrist measurements.')
        expect(panel.get_by_role('button',name='Replay retry')).to_have_count(0)
        page.locator('#performer-status').select_option('different')
        expect(panel.locator('details')).to_have_count(0)
        print(windows)
        Path(__file__).with_name('live-sampled-hold.json').write_text(json.dumps(dict(
            fixture='Constructed 200 ms phone-timed camera samples delivered to deployed room collector',
            replayed=windows,minimum_height_percent=[20,10],missing_wrist_breaks_window=True,
            different_dancers_withhold_comparison=True),indent=2)+'\n')
    finally:
        page.locator('#close').click()
