"""Test actual downloaded reviews and timing with a scripted browser camera feed."""
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from playwright.sync_api import expect, sync_playwright

with TemporaryDirectory(dir=Path.home()) as tmp, sync_playwright() as pw:
    browser = pw.chromium.launch(downloads_path=tmp, executable_path=shutil.which('chromium'), args=['--no-sandbox'])
    page = browser.new_page()
    page.goto('https://arpa.net.ai/dancecoach/10/')
    for key,value in [('phrase','Raise the left wrist.'),('minimum','0.1'),('uncertainty','0.01'),('basis','Scripted phone feed.')]:
        page.locator(f'[name="{key}"]').fill(value)
    page.locator('#setup button').click()
    page.wait_for_url('**/live/**')
    page.evaluate("""async ()=>{
      const c=document.createElement('canvas');c.width=c.height=160;
      const jpeg=await new Promise(r=>c.toBlob(r,'image/jpeg'));
      const network=window.fetch.bind(window);
      let offset=0,seq=0;
      window.feed=false;
      window.fetch=async (url,options)=>{
        if(String(url).endsWith("/counts"))return Response.json([seq,0]);
        if(String(url).includes('/1?after=')){
          if(!window.feed)return new Response(null,{status:204});
          const wristY=seq%7===0?.7:.4;
          const points={left_shoulder:[.5,.6],left_elbow:[.7,.6],left_wrist:[.7,wristY]};
          const time=performance.now()+offset;
          return new Response(jpeg,{headers:{'X-Sequence':++seq,'X-Camera-Source':'1'.repeat(32),
            'X-Draw-Room-Ms':time,'X-Clock-Error-Ms':'1','X-Observation-Available-Ms':time+5,
            'X-Pose':JSON.stringify({detected:true,detected_up_to_two:1,points,inference_ms:1})}});
        }
        const r=await network(url,options);
        if(String(url).endsWith('/1/clock'))offset=(await r.clone().json()).room_ms-performance.now();
        return r;
      };
    }""")
    page.locator('#create').click()
    expect(page.locator('#discussion')).to_be_visible()
    try:
        for name in ['original','retry']:
            page.locator('#begin-'+name).click()
            page.evaluate('window.feed=true')
            page.wait_for_timeout(2400)
            page.evaluate('window.feed=false')
            page.locator('#end-interval').click()
            expect(page.locator('#begin-original')).to_be_enabled()
        page.locator('#view-status').select_option('setup')
        page.locator('#phrase-chat textarea').fill('Did my left wrist peak higher on the retry than in the original? Compare both marked phrases.')
        page.locator('#phrase-chat button').click()
        page.get_by_text('Teacher review of this answer',exact=True).first.click(timeout=60000)
        form=page.locator('#phrase-answers form').first
        for key in ['evidence','wording','change']:
            form.locator('[name="'+key+'"]').select_option('yes')
        form.locator('[name=reason]').fill('Scripted export and replay verification.')
        form.locator('[data-include-images]').check()
        def download(button,name):
            with page.expect_download() as dl:
                button.click()
            path=Path(tmp)/name
            dl.value.save_as(path)
            return path
        review=download(form.locator('[type=submit]'),'review.json')
        records=json.loads(review.read_text())['intervals']
        assert len(records)==2 and all(len(e['wrist_samples'])>=3 for e in records)
        page.locator('#phrase-chat textarea').fill('During the retry, how long did my left wrist stay above my shoulder?')
        page.locator('#phrase-chat button').click()
        citation=page.get_by_role('button',name='Replay retry above shoulder')
        expect(citation).to_be_visible(timeout=60000)
        cited=records[1]['wrist_samples']
        runs=[]
        for f in cited:
            if f['level']<=0:
                continue
            if not runs or runs[-1][-1]['seq']!=f['seq']-1:
                runs.append([])
            runs[-1].append(f)
        first,last=max(((r[0],r[-1]) for r in runs if len(r)>=3),key=lambda pair:pair[1]['draw_ms']-pair[0]['draw_ms'])
        expected=f"{(last['draw_ms']-first['draw_ms'])/1000:.3f} s"
        article=citation.locator('xpath=..')
        answer=article.locator('p').first.inner_text()
        assert expected in answer and f"frames {first['seq']}–{last['seq']}" in answer,answer
        citation.click()
        expect(page.locator('#interval-caption')).to_contain_text(f"frame {last['seq']} ·")
        article.locator('summary').filter(has_text='Teacher review of this answer').click()
        duration_form=article.locator('form')
        for key in ['evidence','wording','change']:
            duration_form.locator('[name="'+key+'"]').select_option('yes')
        duration_form.locator('[name=reason]').fill('Scripted duration citation check.')
        duration_form.locator('[data-include-images]').check()
        duration_review=download(duration_form.locator('[type=submit]'),'duration-review.json')
        timing=download(page.locator('#download-timing'),'timing.json')
    finally:
        page.locator('#close').click()
    page.goto('https://arpa.net.ai/dancecoach/10/review/')
    page.locator('#timing').set_input_files(timing)
    page.locator('#teacher').set_input_files([review,duration_review])
    page.locator('#turn').select_option('0')
    for name in ['original','retry']:
        button=page.get_by_role('button',name='Replay '+name+' sampled hold')
        expect(button).to_be_visible()
        button.click()
    lines=page.locator('#results p').all_text_contents()
    findings=[line for line in lines if 'Sampled wrist hold, frames' in line]
    assert len(findings)==2 and all('0.500 projected arm lengths' in line for line in findings),findings
    page.locator('#turn').select_option('1')
    saved_button=page.get_by_role('button',name='Replay retry above shoulder')
    saved_button.click()
    image=page.locator('[data-interval="retry"] canvas').first
    expect(image).to_have_attribute('aria-label',f"Camera 1 frame {last['seq']}")
    page.wait_for_timeout(450)
    expect(image).to_have_attribute('aria-label',f"Camera 1 frame {last['seq']}")
    invalid=json.loads(duration_review.read_text())
    next(e for e in invalid['intervals'] if e['id']=='retry')['raised_wrist_run']['first_frame']+=1
    duration_review.write_text(json.dumps(invalid))
    page.reload()
    page.locator('#timing').set_input_files(timing)
    page.locator('#teacher').set_input_files([review,duration_review])
    page.locator('#turn').select_option('1')
    expect(page.locator('#results')).to_contain_text('could not confirm this duration citation')
    expect(saved_button).to_have_count(0)
    Path(__file__).with_name('hold-handoff.json').write_text(json.dumps(dict(
        fixture='Browser-generated JPEGs and scripted landmarks on camera 1, live room clock and answer service',
        downloaded=['room timing','teacher review with camera images'],raised_wrist_answer=answer,saved_duration_citation_replayed=True,changed_start_withheld=True,reopened_holds=findings),indent=2)+'\n')
