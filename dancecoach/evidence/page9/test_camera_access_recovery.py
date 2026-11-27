"""Retry camera permission and device loss on the same deployed rehearsal link."""
from contextlib import ExitStack
import json
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

with ExitStack() as stack:
    def client():
        options = webdriver.ChromeOptions()
        for flag in ('--headless=new', '--no-sandbox', '--use-fake-device-for-media-stream',
                     '--use-fake-ui-for-media-stream'):
            options.add_argument(flag)
        return stack.enter_context(webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'), options=options))

    laptop, phone = client(), client()
    laptop.get('https://arpa.net.ai/dancecoach/10/')
    laptop.find_element('name', 'phrase').send_keys('Raise the right wrist on the cue')
    laptop.find_element('name', 'minimum').send_keys('0.10')
    laptop.find_element('css selector', '#setup button').click()
    wait = WebDriverWait(laptop, 20)
    wait.until(lambda d: d.find_element('id', 'create')).click()
    try:
        phone.get(wait.until(lambda d: d.find_element('css selector', '#views a')).get_attribute('href'))
        phone.execute_script("""
            const open=navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
            let first=true;
            navigator.mediaDevices.getUserMedia=async constraints=>{
              if(first){first=false;throw new DOMException('test denial','NotAllowedError');}
              return open(constraints);
            };
        """)
        start = phone.find_element('id', 'start')
        status = phone.find_element('css selector', '[role=status]')
        start.click()
        WebDriverWait(phone, 10).until(lambda _: 'Allow camera access' in status.text and start.is_enabled())
        denied = status.text
        start.click()
        def frame():
            text = laptop.find_element('css selector', '#views p').text
            return int(text.split()[1]) if text.startswith('Frame ') else 0
        wait.until(lambda _: frame() >= 2)
        phone.execute_script("""
            const send=window.fetch.bind(window);
            window.fetch=(url,options)=>{
              if(options?.method!=='PUT' || window.held)return send(url,options);
              window.held=true;
              return new Promise((resolve,reject)=>options.signal.addEventListener('abort',()=>{
                window.aborted=true;reject(new DOMException('Aborted','AbortError'));
              }));
            };
        """)
        WebDriverWait(phone, 10).until(lambda d: d.execute_script('return window.held'))
        phone.execute_script("""
            const track=document.querySelector('video').srcObject.getVideoTracks()[0];
            track.stop();track.dispatchEvent(new Event('ended'));
        """)
        assert start.is_enabled() and 'reconnect' in status.text
        assert phone.execute_script("return window.aborted && !document.querySelector('video').srcObject")
        ended = status.text
        before = frame()
        start.click()
        wait.until(lambda _: frame() >= before + 3)
        result = dict(device='virtual camera in deployed Chromium', permission_denied=denied,
                      simulated_track_ended=ended, pending_upload_aborted=True,
                      subsequent_frames_received=frame()-before)
        Path(__file__).with_name('camera-access-recovery.json').write_text(json.dumps(result, indent=2)+'\n')
    finally:
        laptop.find_element('id','close').click()
