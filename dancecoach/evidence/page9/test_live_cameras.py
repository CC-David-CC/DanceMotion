"""Three isolated Chromium profiles, two synthetic cameras, one live laptop view."""
from contextlib import ExitStack
from tempfile import TemporaryDirectory
import json
from pathlib import Path
from urllib.parse import parse_qs,urlsplit
import requests
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

url='https://arpa.net.ai/dancecoach/9/live/'
with ExitStack() as stack:
    def browser():
        options=webdriver.ChromeOptions()
        for flag in ('--headless=new','--no-sandbox','--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream'):
            options.add_argument(flag)
        return stack.enter_context(webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options))
    viewer=browser()
    downloads=stack.enter_context(TemporaryDirectory(dir=Path.home()))
    viewer.execute_cdp_cmd('Browser.setDownloadBehavior',dict(behavior='allow',downloadPath=downloads))
    viewer.get(url)
    viewer.find_element('id','pose').click()
    viewer.find_element('id','create').click()
    wait=WebDriverWait(viewer,25)
    links=wait.until(lambda b:b.find_elements('css selector','#views a'))
    cameras=[]
    senders=[]
    try:
        for slot,link in enumerate(links,1):
            address=link.get_attribute('href')
            device=browser()
            device.get(address)
            device.find_element('id','start').click()
            WebDriverWait(device,20).until(lambda d:'Sharing camera' in d.find_element('css selector','[role=status]').text)
            cameras.append(device)
            params=parse_qs(urlsplit(address).fragment)
            endpoint=urlsplit(url)._replace(path='/dancecoach/private/rooms/'+params['room'][0],fragment='').geturl()
            header={'Authorization':'Bearer '+params['key'][0]}
            senders.append(header)
            assert requests.get(endpoint+'/'+str(slot),headers=header).status_code==403
            assert requests.put(endpoint+'/'+str(3-slot),headers=header,data=b'').status_code==403
        assert len(cameras)==2
        wait.until(lambda b:all('frame' in p.text.lower() for p in b.find_elements('css selector','#views p')))
        def images():
            return viewer.execute_script("return [...document.querySelectorAll('#views canvas')].map(c=>[c.width,c.height,c.toDataURL()])")
        before=images()
        assert all(w>300 and h>100 for w,h,_ in before)
        wait.until(lambda _:all(a[2]!=b[2] for a,b in zip(before,images())))
        wait.until(lambda b:b.find_element('id','pair').is_enabled())
        viewer.find_element('id','pair').click()
        wait.until(lambda b:len(b.find_elements('css selector','#paired figcaption'))==2)
        live_pair=viewer.find_element('id','paired').text
        WebDriverWait(viewer,65).until(lambda b:all(
            int(p.text.split()[1])>=36 for p in b.find_elements('css selector','#views p')))
        viewer.find_element('id','download-timing').click()
        exported=Path(downloads)/'dancecoach-room-timing.json'
        wait.until(lambda _:exported.exists())
        timing=json.loads(exported.read_text())
        for i,summary in enumerate(timing['camera_summary']):
            assert summary['timed_estimates']>=30,summary
            assert summary['server_sequence_through']>=summary['frames_retrieved']>=summary['timed_estimates']
            upper=[r['available_ms']-r['draw_ms']+r['clock_error_ms'] for r in timing['observations'][i] if r['available_ms'] is not None]
            assert summary['within_1500_ms']==sum(0<=ms<=1500 for ms in upper)
        Path(__file__).with_name('two-camera-timing-browser.json').write_text(json.dumps(timing,indent=2)+'\n')
        for d in cameras:
            d.find_element('id','stop').click()
            assert d.execute_script("return document.querySelector('video').srcObject===null")
        # Publish three tagged samples after stopping the webcams. The latest sample
        # in camera 2 is farther from camera 1 than its preceding sample.
        from io import BytesIO
        from PIL import Image
        image=BytesIO()
        Image.new('RGB',(96,64),'blue').save(image,'JPEG')
        def submit(slot,offset):
            ms=round(stamp+offset,2)
            response=requests.put(endpoint+'/'+str(slot),headers={**senders[slot-1],
                'Content-Type':'image/jpeg','X-Draw-Room-Ms':str(ms),'X-Clock-Error-Ms':'2'},data=image.getvalue())
            response.raise_for_status()
            expected=f'{ms/1000:.3f} s'
            wait.until(lambda b:expected in b.find_elements('css selector','#views p')[slot-1].text)
            return expected
        # Use more recent stamps than earlier webcam samples.
        import time
        time.sleep(.4)
        stamp=requests.get(endpoint+'/1/clock',headers=senders[0]).json()['room_ms']-300
        expected2=submit(2,10)
        expected1=submit(1,20)
        submit(2,150)
        viewer.find_element('id','pair').click()
        wait.until(lambda b:'sampling gap 10 ms' in b.find_element('id','paired').text)
        captions=viewer.find_elements('css selector','#paired figcaption')
        assert expected1 in captions[0].text and expected2 in captions[1].text
        controlled_pair=viewer.find_element('id','paired').text
    finally:
        viewer.find_element('id','close').click()
    wait.until(lambda b:'Room closed' in b.find_element('css selector','[role=status]').text)
    assert requests.get(endpoint+'/1',headers=header).status_code==404
    evidence=dict(url=url,browsers=3,synthetic_camera_streams=2,received_size=[x[:2] for x in before],
                  both_images_changed=True,live_pair=live_pair,controlled_pair=controlled_pair,wrong_slot_and_sender_read_denied=True,closed_room_unavailable=True)
    Path(__file__).with_name('live-cameras-browser.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print(evidence)
