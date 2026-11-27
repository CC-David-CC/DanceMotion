"""Verify timed disagreement evidence, ambiguous-pose exclusion, and paired replay."""
import json
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

opts=webdriver.ChromeOptions()
opts.add_argument('--headless=new')
opts.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=opts) as b:
    wait=WebDriverWait(b,35)
    b.get('https://arpa.net.ai/dancecoach/9/live/')
    def click(id_): b.find_element('id',id_).click()
    click('pose')
    click('create')
    wait.until(lambda d:d.find_element('id','discussion').is_displayed())
    try:
        b.find_element('css selector','#phrases summary').click()
        click('begin-original')
        b.execute_async_script("""
            const done=arguments[0];
            import('./intervals.js').then(async ({collectInterval})=>{
              const canvas=document.createElement('canvas');canvas.width=canvas.height=320;
              const blob=await new Promise(resolve=>canvas.toBlob(resolve,'image/jpeg'));
              for(const [i,h,v,n,otherCount] of [[0,0,.1,1,1],[1,.2,-.1,1,1],[2,.45,-.2,2,1],[3,-.1,.3,1,2]]){
                for(const [slot,seq,rise,count] of [[1,i+1,h,n],[2,i+11,v,otherCount]]){
                  const pose={detected_up_to_two:count,points:{left_shoulder:[.5,.5],left_elbow:[.6,.5],left_wrist:[.6,.5-rise]}};
                  collectInterval(slot,seq,blob,pose,performance.now(),320,320,null,0,null,
                                  {draw_ms:1000+i*500+slot*10,clock_error_ms:3});
                }
              }
              done();
            }).catch(e=>done(String(e)));
        """)
        click('end-interval')
        note=wait.until(lambda d:(s if 'measurable pairs' in (s:=d.find_element('id','interval-note').text) else None))
        for expected in ['3 of 4','1 of 2 measurable pairs','20.0% of image height above','10.0% of image height below']:
            assert expected in note,note
        label='Compare camera 1 frame 2 with camera 2 frame 12'
        b.find_element('xpath',f'//button[text()="{label}"]').click()
        caption=wait.until(lambda d:(s if 'frame 12' in (s:=d.find_element('id','interval-other').text) else None))
        assert '10 ms' in caption and '±6 ms' in caption,caption
        assert wait.until(lambda d:d.execute_script('''
            return ['#interval-canvas','#interval-other canvas'].every(sel=>{
              const c=document.querySelector(sel), p=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
              let count=0;for(let i=0;i<p.length;i+=4)if(p[i]===96 && p[i+1]===225 && p[i+2]===204)count++;
              return count>30;
            });
        '''))
        form=b.find_element('id','phrase-chat')
        form.find_element('tag name','textarea').send_keys('At the measured peak frame in camera 1, where did each camera show the left wrist relative to its shoulder?')
        form.find_element('tag name','button').click()
        article=wait.until(lambda d:d.find_element('css selector','#phrase-answers article'))
        article.find_element('xpath',f'.//button[text()="{label}"]').click()
        answer=article.find_element('tag name','p').text
        assert 'above' in answer.lower() and 'below' in answer.lower(),answer
        Path(__file__).with_name('opposite-views-browser.json').write_text(json.dumps(dict(
            fixture='Constructed pose and timing observations in a deployed browser room with blank JPEGs.',
            note=note,both_overlays_verified=True,paired_replay=caption,answer=answer,cited_pair=label),indent=2)+'\n')
    finally: click('close')
