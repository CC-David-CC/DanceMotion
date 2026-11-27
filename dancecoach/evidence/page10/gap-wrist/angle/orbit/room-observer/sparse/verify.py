"""Drive the deployed review. Use cuff pixels solely at simulated reviewer taps."""
import json
from pathlib import Path
import argparse
import tempfile
import time
import numpy as np
from PIL import Image
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait,Select

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--full',action='store_true')
full=parser.parse_args().full
here=Path(__file__).resolve().parent
downloads=Path.home()/'Downloads'
downloads.mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(dir=downloads) as directory:
    o=webdriver.ChromeOptions();o.add_argument('--headless=new');o.add_argument('--no-sandbox')
    o.add_experimental_option('prefs',{'download.default_directory':directory})
    with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=o) as b:
        b.execute_cdp_cmd("Browser.setDownloadBehavior",{"behavior":"allow","downloadPath":directory})
        b.set_window_size(420,850);wait=WebDriverWait(b,15)
        b.get('https://arpa.net.ai/dancecoach/10/camera-gap/#right-wrist')
        b.find_element('partial link text','follow it through unmarked').click()
        for take,n in [('right912small',18),('wave914small',25)]:
            for policy in (('at_loss',) if full else ('at_loss','every_second')):
                Select(b.find_element('id','take')).select_by_value(take)
                b.find_element('id','reset').click()
                if b.find_element('id','full').is_selected()!=full:b.find_element('id','full').click()
                for i in range(n):
                    wait.until(lambda _:f'sample {i+1} of {n}' in b.find_element('id','time').text)
                    advance=b.find_element('id','advance')
                    reading=b.find_element('id','reading').text
                    need=i==0 or 'interrupted' in reading or 'becomes visible' in reading or (policy=='every_second' and i%5==0)
                    if need:
                        taps=[]
                        for view in ('front','oblique'):
                            path=here.parent/'handedness/cuff/observations'/take/'room'/view/f'frame-{i*10+1:04d}.jpg'
                            r,g,blue=np.asarray(Image.open(path)).astype(int).transpose(2,0,1)
                            y,x=np.where((r>110)&(blue>100)&(r-g>65)&(blue-g>55))
                            taps.append([float(x.mean()),float(y.mean())] if len(x)>=4 else None)
                        if all(taps):
                            for canvas,p in zip(b.find_elements('tag name','canvas'),taps):
                                b.execute_script("""const [c,p]=arguments,r=c.getBoundingClientRect();c.dispatchEvent(new MouseEvent('click',{clientX:r.left+p[0]*r.width/320,clientY:r.top+p[1]*r.height/320}));""",canvas,p)
                    if i+1<n:
                        (advance if advance.is_enabled() else b.find_element('id','skip')).click()
                b.find_element('id','save').click()
                p=Path(directory)/f'{take}-wrist-review.json'
                wait.until(lambda _:p.exists())
                review=json.loads(p.read_text());p.unlink()
                assert review['take']==take and review['observations'][0]['method']=='reviewer selection'
                (here/f'{take}-{policy}{"-full" if full else ""}.json').write_text(json.dumps(review,indent=2)+'\n')
