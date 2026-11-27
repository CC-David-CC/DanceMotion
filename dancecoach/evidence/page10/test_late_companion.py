"""Exercise post-mark retrieval and capture-time rejection on the deployed phrase collector."""
import json
import shutil
from pathlib import Path
from playwright.sync_api import expect, sync_playwright

with sync_playwright() as pw:
    b=pw.chromium.launch(executable_path=shutil.which('chromium'),args=['--no-sandbox'])
    p=b.new_page()
    p.goto('https://arpa.net.ai/dancecoach/9/live/')
    p.locator('#pose').check()
    p.locator('#create').click()
    expect(p.locator('#discussion')).to_be_visible()
    p.locator('#phrases > summary').click()
    results=[]
    try:
        for count in (3,120):
            p.locator('#begin-original').click()
            p.evaluate("""async count=>{
              const {collectInterval}=await import('./intervals.js');
              const c=document.createElement('canvas');c.width=c.height=120;
              const jpeg=await new Promise(r=>c.toBlob(r,'image/jpeg'));
              const start=performance.now();
              await new Promise(r=>setTimeout(r,300));
              const pose={points:{left_shoulder:[.5,.5],left_wrist:[.5,.3]},detected_up_to_two:1};
              const add=(slot,id,tick,at)=>collectInterval(slot,id,jpeg,pose,performance.now(),120,120,at,0,
                null,{draw_ms:1000+2*tick,clock_error_ms:0});
              for(let i=1;i<=count;i++)add(1,i,i,start+2*i);
              if(count<120)document.querySelector('#end-interval').click();
              await new Promise(r=>setTimeout(r,400));
              add(2,73,count,start+2*count);
              add(2,74,count-1,performance.now()-10);
              add(1,count+1,count+1,performance.now()-5);
            }""",count)
            button=p.get_by_role('button',name='Inspect camera 2 frame 73 received after the end mark')
            expect(button).to_be_visible()
            note=p.locator('#interval-note').inner_text()
            assert f'1/{count} snapshots' in note and ('Snapshot limit reached' in note)==(count==120),note
            button.click()
            expect(p.locator('#interval-caption')).to_contain_text(f'camera 1 · frame {count} ·')
            expect(p.locator('#interval-other figcaption')).to_contain_text('after the end mark')
            p.locator('#phrase-chat textarea').fill('Which camera frame was received after I ended the original phrase, and which primary frame did it match?')
            p.locator('#phrase-chat button').click()
            article=p.locator('#phrase-answers article').first
            citation=article.get_by_role('button',name='Inspect late arrival · camera 2 frame 73')
            expect(citation).to_be_visible(timeout=45000)
            answer=article.locator('p').first.inner_text()
            assert '73' in answer and str(count) in answer,answer
            citation.click()
            expect(p.locator('#interval-other figcaption')).to_contain_text('frame 73')
            results.append(dict(primary_count=count,coach_answer=answer,note=note,paired_caption=p.locator('#interval-other figcaption').inner_text()))
    finally:p.locator('#close').click()
    Path(__file__).with_name('late-companion.json').write_text(json.dumps(results,indent=2)+'\n')
