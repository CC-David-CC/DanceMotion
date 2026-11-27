"""Download opted-in timing after simulated expiry and check that the next room starts empty."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import ExitStack
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

with ExitStack() as stack:
    def client():
        opt=webdriver.ChromeOptions()
        for flag in ('--headless=new','--no-sandbox','--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream'):
            opt.add_argument(flag)
        return stack.enter_context(webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=opt))
    laptop,phone=client(),client()
    folder=Path(stack.enter_context(TemporaryDirectory(dir=Path.home())))
    laptop.execute_cdp_cmd('Browser.setDownloadBehavior',dict(behavior='allow',downloadPath=str(folder)))
    laptop.get('https://arpa.net.ai/dancecoach/9/live/')
    laptop.execute_script("""
       const timer=window.setTimeout,send=window.fetch.bind(window);
       window.setTimeout=(f,ms,...args)=>{
         if(ms===1800000)window.triggerExpiry=f;
         return timer(f,ms,...args);
       };
       window.fetch=async(url,opts)=>{
         const r=await send(url,opts);
         if(opts?.method==='POST' && String(url).endsWith('/rooms') && r.ok){
           const room=await r.clone().json();
           window.endTestRoom=()=>send(url+'/'+room.id,{method:'DELETE',headers:{Authorization:'Bearer '+room.viewer}});
         }
         return r;
       };
    """)
    wait=WebDriverWait(laptop,20)
    get=lambda id:laptop.find_element('id',id)
    normal='--close' in sys.argv
    try:
        if normal:get('pose').click()
        get('create').click()
        wait.until(lambda _:get('close').is_displayed())
        assert not get('retain-timing').is_selected()
        get('retain-timing').click()
        phone.get(laptop.find_element('css selector','#views a').get_attribute('href'))
        phone.find_element('id','start').click()
        wait.until(lambda _:laptop.find_element('css selector','#views p').text.startswith('Frame '))
        if normal:
            wait.until(lambda _:int(laptop.find_element('css selector','#views p').text.split()[1])>=36)
            get('close').click()
            wait.until(lambda _:not get('close').is_displayed())
        else:
            laptop.execute_script('return window.endTestRoom().then(()=>window.triggerExpiry())')
        assert not get('close').is_displayed() and get('discard-timing').is_displayed()
        assert not laptop.find_elements('css selector','#views canvas')
        get('download-timing').click()
        p=folder/'dancecoach-room-timing.json'
        wait.until(lambda _:p.is_file())
        record=json.loads(p.read_text())
        assert record['observations'][0]
        if normal:
            summary,empty=record['camera_summary']
            assert empty is None and record['counts_at_close']==[summary['server_sequence_through'],0]
            assert summary['server_sequence_through']>=summary['frames_retrieved']>=summary['timed_estimates']>=30
            rows=record['observations'][0]
            within=sum(0<=r['available_ms']-r['draw_ms']+r['clock_error_ms']<=1500 for r in rows
                       if all(r[k] is not None for k in ('available_ms','draw_ms','clock_error_ms')))
            assert summary['within_1500_ms']==within
        else:
            assert record['camera_summary']==[None,None]
        assert record['ended_at'] and record['export_scope']
        room_tab=laptop.current_window_handle
        get('review-timing').click()
        review_tab=wait.until(lambda b:next((tab for tab in b.window_handles if tab!=room_tab),None))
        laptop.switch_to.window(review_tab)
        get('timing').send_keys(str(p))
        wait.until(lambda _:'Room timing loaded' in get('status').text)
        timing_summary=get('results').text
        assert f"{len(record['observations'][0])} retained snapshots" in timing_summary
        if normal:
            assert 'every frame accepted before the room closed' in timing_summary
            assert ('Freshness target met' if summary['passed_at_export'] else 'Freshness target missed') in timing_summary
        else:
            assert 'Final server sequence counts unavailable' in timing_summary
            assert 'Freshness target met' not in timing_summary
        assert not get('turn-label').is_displayed()
        laptop.close()
        laptop.switch_to.window(room_tab)
        get('discard-timing').click()
        assert not get('download-timing').is_displayed()
        get('create').click()
        wait.until(lambda _:get('close').is_displayed())
        assert not get('retain-timing').is_selected()
        get('close').click()
        wait.until(lambda _:not get('close').is_displayed())
        assert not get('download-timing').is_displayed()
        Path(__file__).with_name('final-room-counts-browser.json' if normal else 'ended-timing-browser.json').write_text(json.dumps(dict(
            test='Public Chromium session, fake webcam, normal room close' if normal else 'Public Chromium session, fake webcam, server room deleted and client expiry callback triggered',
            observations_retained=len(record['observations'][0]),freshness_summary=record['camera_summary'],
            reviewed_timing_without_phone_file=True,discarded=True,new_room_default_retention=False,shared_images_cleared=True),indent=2)+'\n')
    finally:
        laptop.execute_script('return window.endTestRoom?.()')
