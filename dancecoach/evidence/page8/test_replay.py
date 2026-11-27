"""Exercise synchronized playback and seeking on mobile-width Chromium."""
import json
import sys
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import Select, WebDriverWait

url = sys.argv[1]
options = webdriver.ChromeOptions()
options.add_argument('--headless=new')
options.add_argument('--no-sandbox')
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'), options=options) as browser:
    browser.set_window_size(400, 800)
    browser.get(url)
    wait = WebDriverWait(browser, 15)
    js = browser.execute_script
    result = {}
    for side, count in [('right',290),('left',170)]:
        Select(browser.find_element('id','clip')).select_by_value(side)
        wait.until(lambda _:js("return frame.max===arguments[0] && document.querySelector('video').readyState>=2",str(count)))
        assert js("return document.documentElement.scrollWidth <= innerWidth")
        assert js("return document.querySelector('video').videoWidth") == 640
        js("document.querySelector('video').play()")
        wait.until(lambda _:js("return Number(frame.value)>10"))
        for i in [count, 71]:
            js("frame.value=arguments[0]; frame.dispatchEvent(new Event('input'))", i)
            wait.until(lambda _:js("return !document.querySelector('video').seeking && Number(frame.value)===arguments[0]",i))
            assert abs(js("return document.querySelector('video').currentTime")-(i-1)/50)<.02
            assert f'{i/50:.2f} s' in browser.find_element('id','time').text
        canvas="return document.querySelector('canvas').toDataURL()"
        Select(browser.find_element('id','projection')).select_by_value('plan')
        overhead=js(canvas)
        Select(browser.find_element('id','projection')).select_by_value('front')
        assert overhead!=js(canvas)
        Select(browser.find_element('id','projection')).select_by_value('moving-image')
        # Verify the crop contains actual video pixels, plus a colored marker at its recovered pixel.
        checks=browser.execute_async_script("""const done=arguments[arguments.length-1];
          fetch(clip.value+'.json').then(r=>r.json()).then(data=>{
            const c=document.querySelector('canvas'), ctx=c.getContext('2d');
            const ref=document.createElement('canvas');ref.width=760;ref.height=340;
            ref.getContext('2d').drawImage(document.querySelector('video'),0,0,320,320,210,0,340,340);
            const rgb=(ct,x,y)=>Array.from(ct.getImageData(x,y,1,1).data).join();
            const [u,v]=data.moving_overlay_px[Number(frame.value)-1][0];
            const x=Math.round(210+u*340/320)-4,y=Math.round(v*340/320);
            done([rgb(ctx,230,30)===rgb(ref.getContext('2d'),230,30),
                  rgb(ctx,x,y)!==rgb(ref.getContext('2d'),x,y)]);
          });""")
        assert checks==[True,True],checks
        result[side]=dict(moving_image_and_marker_verified=True,frames=count,seek_frames=[count,71],playback_verified=True,projection_switch_verified=True)
    if url.startswith('https://arpa.net.ai/'):
        Path(__file__).with_name('replay-browser.json').write_text(json.dumps(dict(url=url,clips=result),indent=2)+'\n')
    print(result)
