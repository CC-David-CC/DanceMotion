"""Exercise camera selection and cancellation on a deployed sender with two virtual cameras."""
import json
from contextlib import ExitStack
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import Select,WebDriverWait

with ExitStack() as stack:
    def client():
        options=webdriver.ChromeOptions()
        for flag in ('--headless=new','--no-sandbox','--use-fake-ui-for-media-stream',
                     '--use-fake-device-for-media-stream=device-count=2'):
            options.add_argument(flag)
        return stack.enter_context(webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options))
    laptop,phone=client(),client()
    laptop.get('https://arpa.net.ai/dancecoach/10/')
    laptop.find_element('name','phrase').send_keys('Raise the right wrist')
    laptop.find_element('name','minimum').send_keys('0.1')
    Select(laptop.find_element('name','side')).select_by_value('right')
    laptop.find_element('css selector','#setup button').click()
    WebDriverWait(laptop,15).until(lambda b:'rehearsal=1' in b.current_url)
    laptop.find_element('id','pose').click()
    laptop.find_element('id','create').click()
    wait=WebDriverWait(phone,20)
    try:
        link=WebDriverWait(laptop,15).until(lambda b:b.find_element('css selector','#views a')).get_attribute('href')
        phone.get(link)
        picker=Select(phone.find_element('id','device-camera'))
        picker.select_by_value('user')
        phone.execute_script("""
          const open=navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
          let release;
          const gate=new Promise(resolve=>release=resolve);
          window.releaseCamera=release;
          window.requests=[];
          navigator.mediaDevices.getUserMedia=async constraints=>{
            requests.push(constraints.video);
            const media=await open(constraints);
            if(requests.length===1){window.held=media.getVideoTracks()[0];await gate;}
            return media;
          };
        """)
        laptop.find_element('css selector','#phrases summary').click()
        def mark_laptop(kind):
            label=laptop.find_element('css selector','#views p')
            wait_laptop=WebDriverWait(laptop,15)
            def seq():
                return int(label.text.split()[1]) if label.text.startswith('Frame ') else 0
            initial=seq()
            laptop.find_element('id','begin-'+kind).click()
            wait_laptop.until(lambda _:seq()>=initial+6)
            laptop.find_element('id','end-interval').click()
            wait_laptop.until(lambda b:kind+' · camera' in b.find_element('id','interval-note').text)
        def click(key): phone.find_element('id',key).click()
        click('start')
        wait.until(lambda b:b.execute_script('return !!window.held'))
        click('stop')
        phone.execute_script('releaseCamera()')
        wait.until(lambda b:b.execute_script("return held.readyState==='ended' && !document.querySelector('video').srcObject"))
        click('start')
        wait.until(lambda b:len(b.find_elements('css selector','#device-camera [data-device]'))==2)
        assert phone.execute_script("return requests[1].facingMode.ideal==='user'")
        current=picker.first_selected_option.get_attribute('value')
        second=next(o.get_attribute('value') for o in picker.options if o.get_attribute('value').startswith('device:') and o.get_attribute('value')!=current)
        phone.find_element('css selector','#camera details summary').click()
        wait.until(lambda b:b.find_element('id','mark-reference').is_enabled())
        click('mark-reference')
        mark_laptop('original')
        click('mark-reference')
        click('stop')
        picker.select_by_value(second)
        click('start')
        wait.until(lambda b:b.execute_script("""
          const track=document.querySelector('video').srcObject?.getVideoTracks()[0];
          return track && track.getSettings().deviceId===arguments[0] && requests.at(-1).deviceId.exact===arguments[0];
        """,second[7:]))
        wait.until(lambda b:'Sharing camera 1' in b.find_element('css selector','[role=status]').text)
        phone.execute_script('window.captureExport=URL.createObjectURL.bind(URL); URL.createObjectURL=b=>{window.savedExport=b;return captureExport(b);}')
        click('mark-reference')
        mark_laptop('retry')
        click('mark-reference')
        click('save-reference')
        sources=phone.execute_async_script('const done=arguments[0];savedExport.text().then(s=>done(JSON.parse(s).marks.map(m=>m.camera_source)))')
        assert sources==[1,1,2,2],sources
        assert not phone.find_element('id','device-camera').is_enabled()
        assert picker.first_selected_option.text in phone.find_element('id','active-lens').text
        WebDriverWait(laptop,10).until(lambda b:'Frame ' in b.find_element('css selector','#views p').text)
        click('stop')
        assert phone.find_element('id','device-camera').is_enabled()
        Select(laptop.find_element('id','view-status')).select_by_value('setup')
        message=laptop.find_element('id','interval-result').text
        assert 'primary camera source changed' in message,message
        laptop.find_element('css selector','#phrase-chat textarea').send_keys('Did the right wrist reach the requested increase on the retry? Compare both.')
        laptop.find_element('css selector','#phrase-chat button').click()
        answer=WebDriverWait(laptop,40).until(lambda b:b.find_element('css selector','#phrase-answers article p')).text
        assert 'primary camera source changed' in answer,answer
        result=dict(live_comparison=message,coach_answer=answer,source='Two virtual cameras on deployed Chromium sender',cancelled_pending_track_released=True,
                    front_preference_requested=True,exact_second_device_confirmed=True,exported_source_numbers=sources,laptop_received_frame=True)
        Path(__file__).with_name('camera-choice-browser.json').write_text(json.dumps(result,indent=2)+'\n')
    finally:
        laptop.find_element('id','close').click()
