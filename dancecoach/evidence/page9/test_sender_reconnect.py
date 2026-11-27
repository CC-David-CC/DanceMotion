"""Check private camera sharing across a lost upload, recalibration failure and Stop."""
from contextlib import ExitStack
import json
from pathlib import Path
import time

from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

with ExitStack() as stack:
    def device():
        opts=webdriver.ChromeOptions()
        for flag in ('--headless=new','--no-sandbox','--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream'):
            opts.add_argument(flag)
        return stack.enter_context(webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=opts))
    viewer,phone=device(),device()
    viewer.get('https://arpa.net.ai/dancecoach/9/live/')
    viewer.find_element('id','create').click()
    wait=WebDriverWait(viewer,20)
    try:
        link=wait.until(lambda d:d.find_element('css selector','#views a')).get_attribute('href')
        phone.get(link)
        phone.execute_script("""
          window.stamps=[];
          window.clockFailures=0;
          window.clocksAfterFailure=0;
          const send=window.fetch.bind(window);
          window.fetch=async(path,opts)=>{
            if(opts?.method==='PUT'){
              stamps.push(Number(opts.headers.get('X-Draw-Room-Ms')));
              if(stamps.length===1 || window.disconnect)throw new TypeError('Synthetic offline');
            }
            if(String(path).endsWith('/clock') && stamps.length===1){
              if(!clockFailures++){return new Response('',{status:503});}
              clocksAfterFailure++;
            }
            return send(path,opts);
          };
        """)
        phone.find_element('id','start').click()
        WebDriverWait(phone,20).until(lambda d:'Retrying' in d.find_element('css selector','[role=status]').text)
        assert not phone.find_element('id','mark-reference').is_enabled()
        wait.until(lambda d:'Frame ' in d.find_element('css selector','#views p').text)
        stamps,clocks=phone.execute_script('return [stamps.slice(0,2),clocksAfterFailure]')
        assert stamps[1]-stamps[0]>=1800 and clocks>=3
        phone.execute_script('window.disconnect=true')
        WebDriverWait(phone,10).until(lambda d:'Retrying' in d.find_element('css selector','[role=status]').text)
        phone.find_element('id','stop').click()
        count=phone.execute_script('return stamps.length')
        time.sleep(1.3)
        assert phone.execute_script("return stamps.length===arguments[0] && !document.querySelector('video').srcObject",count)
        assert phone.find_element('id','start').is_enabled()
        phone.execute_script('window.disconnect=false')
        phone.find_element('id','start').click()
        WebDriverWait(phone,15).until(lambda d:'Sharing camera' in d.find_element('css selector','[role=status]').text)
        viewer.find_element('id','close').click()
        WebDriverWait(phone,15).until(lambda d:d.find_element('id','start').is_enabled())
        assert phone.execute_script("return !document.querySelector('video').srcObject")
        Path(__file__).with_name('sender-reconnect-browser.json').write_text(json.dumps(dict(
            fixture='Two deployed Chromium clients, synthetic camera, injected request failures',
            elapsed_between_failed_and_delivered_samples_ms=round(stamps[1]-stamps[0]),
            successful_clock_requests_before_recovery=clocks,laptop_displayed_frame=True,
            reference_marking_disabled_during_retry=True,stopped_during_retry=True,restarted_after_stop=True,closed_room_released_camera=True),indent=2)+'\n')
    finally:
        close=viewer.find_element('id','close')
        if close.is_displayed():close.click()
