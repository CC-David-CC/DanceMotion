"""Exercise the deployed live two-person association, loss, and order-change gates."""
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from PIL import Image
import requests
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

here=Path(__file__).resolve().parent
person=Image.open(here.parents[1]/'observer/live-pose/pose.jpg').convert('RGB').resize((240,160))
opts=webdriver.ChromeOptions()
opts.add_argument('--headless=new')
opts.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=opts) as b:
    b.get('https://arpa.net.ai/dancecoach/9/live/')
    b.find_element('id','pose').click()
    b.find_element('id','create').click()
    wait=WebDriverWait(b,15)
    link=wait.until(lambda d:d.find_element('css selector','#views a')).get_attribute('href')
    params=parse_qs(urlsplit(link).fragment)
    path='https://arpa.net.ai/dancecoach/private/rooms/'+params['room'][0]+'/1'
    def send(seq,offset=None,source=None):
        image=Image.new('RGB',(480,160))
        if offset is not None:
            image.paste(person,(offset,0))
            image.paste(person,(240-offset,0))
        jpeg=BytesIO()
        image.save(jpeg,'JPEG',quality=85)
        headers={'Content-Type':'image/jpeg','Authorization':'Bearer '+params['key'][0]}
        if source:headers['X-Camera-Source']=source
        requests.put(path,data=jpeg.getvalue(),headers=headers,timeout=10).raise_for_status()
        wait.until(lambda d:d.find_element('css selector','#views p').text.startswith(f'Frame {seq} ·'))
    try:
        send(1,0)
        b.find_element('xpath','//button[text()="Inspect both poses in frame 1"]').click()
        follow=wait.until(lambda d:d.find_element('xpath','//button[text()="Follow selected pose in live view"]'))
        follow.click()
        def overlay(selector):
            return b.execute_script("""
                const c=document.querySelector(arguments[0]), a=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
                let left=0,right=0;
                for(let i=0;i<a.length;i+=4)if(a[i]===96 && a[i+1]===225 && a[i+2]===204){
                  if((i/4)%c.width<c.width/2)left++;else right++;
                }
                return [left,right];
            """,selector)
        first=overlay('#views section section canvas')
        frames=[]
        for seq in range(2,5):
            send(seq,1-seq)
            status=b.find_element('css selector','#views > section > p:last-child').text
            pixels=overlay('#views > section > canvas')
            assert f'following from frame 1 · frame {seq}' in status and max(pixels)>0,(status,b.find_element('css selector','#views p').text)
            assert (pixels[0]>pixels[1])==(first[0]>first[1]),pixels
            frames.append(dict(frame=seq,status=status,overlay_pixels=pixels))
        send(5,2)
        lost=b.find_element('css selector','#views > section > p:last-child').text
        assert 'Track lost at frame 5' in lost
        send(6,0)
        assert b.find_element('css selector','#views > section > p:last-child').text==lost
        b.find_element('xpath','//button[text()="Inspect last matched pose · frame 4"]').click()
        wait.until(lambda d:d.execute_script("return document.querySelector('#views section section p')?.textContent.includes('frame 4 · pose')"))
        assert overlay('#views section section canvas')==frames[-1]['overlay_pixels']
        assignment=b.execute_async_script("""
            const done=arguments[0];
            import('./inspect-pose.js').then(({matchShoulders:m})=>{
              const p=x=>({left_shoulder:[x-.05,.5],right_shoulder:[x+.05,.5]});
              done([m([p(.2),p(.8)],[p(.81),p(.21)],[480,160]),
                    m([p(.45),p(.53)],[p(.48),p(.51)],[480,160])]);
            });
        """)
        assert assignment==[[1,0],None],assignment
        def click(id_): b.find_element('id',id_).click()
        b.find_element('css selector','#phrases summary').click()
        send(7,0)
        b.find_element('xpath','//button[text()="Inspect both poses in frame 7"]').click()
        wait.until(lambda d:d.execute_script("return document.querySelector('#views section section p')?.textContent.includes('frame 7 · pose')"))
        b.find_element('xpath','//button[text()="Follow selected pose in live view"]').click()
        seq=7
        for kind in ('original','retry'):
            click('begin-'+kind)
            for _ in range(4):
                seq+=1
                send(seq,0)
            click('end-interval')
            while not b.find_element('id','begin-original').is_enabled():
                seq+=1
                send(seq,0)
            note=b.find_element('id','interval-note').text
            assert 'Pose 1 from frame 7 associated in' in note,note
        comparison=b.find_element('id','interval-result').text
        assert 'Difference 0.00' in comparison,comparison
        click('play-retry')
        wait.until(lambda d:'selected pose overlay' in d.find_element('id','interval-caption').text)
        click('begin-retry')
        for _ in range(4):
            seq+=1
            send(seq,2)
        click('end-interval')
        wait.until(lambda d:d.find_element('id','begin-original').is_enabled())
        missing=b.find_element('id','interval-result').text
        assert 'no measurable samples' in missing,missing
        form=b.find_element('id','phrase-chat')
        form.find_element('tag name','textarea').send_keys('Which camera, frame, and pose number did I select to follow for the original phrase?')
        form.find_element('tag name','button').click()
        answer=wait.until(lambda d:d.find_element('css selector','#phrase-answers article p')).text
        assert '7' in answer and '1' in answer,answer
        def freeze(frame):
            b.find_element('xpath',f'//button[text()="Inspect both poses in frame {frame}"]').click()
            wait.until(lambda d:d.execute_script("return document.querySelector('#views section section p')?.textContent.includes(arguments[0])",f'frame {frame} · pose'))
        def tracking():
            return b.find_element('css selector','#views > section > p:last-child').text
        first=seq+1
        send(first,0,'a'*32)
        freeze(first)
        follow=b.find_element('xpath','//button[text()="Follow selected pose in live view"]')
        follow.click()
        send(first+1,0,'a'*32)
        assert 'following from frame' in tracking(),tracking()
        send(first+2,0,'b'*32)
        switched=tracking()
        assert 'camera source changed' in switched,switched
        follow.click()
        assert 'could not be followed' in tracking(),tracking()
        send(first+3,0,'b'*32)
        freeze(first+3)
        b.find_element('xpath','//button[starts-with(text(),"Confirm same dancer as frame")]').click()
        confirmed=tracking()
        assert f'Reviewer resumed the dancer from frame {first}' in confirmed,confirmed
        send(first+4,0,'b'*32)
        assert f'following from frame {first} · frame {first+4}' in tracking(),tracking()
        (here/'follow-pose-browser.json').write_text(json.dumps(dict(
            fixture='Two copies of a public pose photo translated apart by one pixel per sample; both still present in the loss frame',
            frames=frames,source_switch_loss=switched,source_switch_resume=confirmed,stale_selection_blocked=True,origin_answer=answer,tracked_comparison=comparison,loss_during_retry=missing,tracked_replay=True,loss=lost,automatic_reacquisition=False,last_matched_snapshot_verified=4,
            constructed_reversed_candidate_assignment=assignment[0],constructed_overlap_assignment=assignment[1]),indent=2)+'\n')
    finally:
        b.find_element('id','close').click()
