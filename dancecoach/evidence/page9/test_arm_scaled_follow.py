"""Score the selected live overlay on moving composites with known source-panel identity."""
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import urlsplit, parse_qs

from PIL import Image
import requests
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

folder=Path(__file__).resolve().parent/'moving-pair'
inputs=sorted(folder.glob('*.jpg'))
assert len(inputs)==30
alternate=folder/'swapped-scale'
alternate.mkdir(exist_ok=True)
for i,path in enumerate(inputs):
    right=Image.open(path).crop((0,0,240,320)).resize((192,256))
    left=Image.open(inputs[(i+5)%30]).crop((240,0,480,320))
    frame=Image.new('RGB',(480,320))
    frame.paste(left,(0,0));frame.paste(right,(264,64))
    frame.save(alternate/path.name,quality=85)

options=webdriver.ChromeOptions()
options.add_argument('--headless=new')
options.add_argument('--no-sandbox')
reports={}
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'),options=options) as b:
    b.get('https://arpa.net.ai/dancecoach/9/live/')
    wait=WebDriverWait(b,15,poll_frequency=.05)
    b.find_element('id','pose').click()
    b.find_element('id','search-second').click()
    for name,paths in [('original',inputs),('swapped_scale',sorted(alternate.glob('*.jpg')))]:
        b.find_element('id','create').click()
        link=wait.until(lambda d:d.find_element('css selector','#views a')).get_attribute('href')
        params=parse_qs(urlsplit(link).fragment)
        endpoint='https://arpa.net.ai/dancecoach/private/rooms/'+params['room'][0]+'/1'
        def fractions(selector):
            return b.execute_script("""
                const c=document.querySelector(arguments[0]), data=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
                let left=0,total=0;
                for(let i=0;i<data.length;i+=4)if(data[i]===96 && data[i+1]===225 && data[i+2]===204){
                  total++;if(i/4%c.width<c.width/2)left++;
                }
                return total?[left,total-left]:[0,0];
            """,selector)
        rows=[]
        active=False
        try:
            for seq,path in enumerate(paths,1):
                requests.put(endpoint,data=path.read_bytes(),headers={'Authorization':'Bearer '+params['key'][0],
                             'Content-Type':'image/jpeg'},timeout=10).raise_for_status()
                label=wait.until(lambda d:(s if (s:=d.find_element('css selector','#views p').text).startswith(f'Frame {seq} ·') else None))
                status=b.find_element('css selector','#views > section > p:last-child').text
                row=dict(frame=seq,pair='Multiple poses' in label,status=status)
                if active and 'following from frame' in status:
                    counts=fractions('#views > section > canvas')
                    row['correct_panel']=counts[expected]>counts[1-expected]
                else:
                    active=False
                    if row['pair']:
                        b.find_element('xpath',f'//button[text()="Inspect both poses in frame {seq}"]').click()
                        wait.until(lambda d:d.execute_script("return document.querySelector('#views section section p')?.textContent.includes(arguments[0])",f'frame {seq} · pose'))
                        counts=fractions('#views section section canvas')
                        if max(counts):
                            expected=int(counts[1]>counts[0])
                            b.find_element('xpath','//button[text()="Follow selected pose in live view"]').click()
                            active=True
                            row['reviewer_started_on_panel']=expected
                rows.append(row)
        finally:
            b.find_element('id','close').click()
            wait.until(lambda d:d.find_element('id','create').is_enabled())
        reports[name]=dict(frames=rows,correct_links=sum(r.get('correct_panel') is True for r in rows),
                           wrong_links=sum(r.get('correct_panel') is False for r in rows),
                           selections=sum('reviewer_started_on_panel' in r for r in rows))
    candidates=[row['candidates'] for row in json.loads((folder/'second-search.json').read_text()) if row['mode']=='pair']
    gates=b.execute_async_script("""
        const [frames,done]=arguments;
        import('./inspect-pose.js').then(({matchShoulders:m})=>{
          const legacy=frames.map(row=>row.map(({left_shoulder,right_shoulder})=>({left_shoulder,right_shoulder})));
          const links=f=>f.map((r,i)=>i?m(f[i-1],r,[480,320]):null);
          const close=x=>({left_shoulder:[x,.4],right_shoulder:[x+.004,.4],
                           left_elbow:[x,.55],right_elbow:[x+.004,.55]});
          const ambiguous=m([close(.46),close(.55)],[close(.49),close(.52)],[480,320]);
          done({shoulders_only:links(legacy),shoulders_and_upper_arms:links(frames),ambiguous});
        });
    """,candidates)
assert gates['ambiguous'] is None
report=dict(assignments=gates,fixture='30 moving composite frames at source 10 Hz. Second layout swaps panels, scales jacks to 80%, and offsets plié by five frames with wraparound.',
            measure='Selected teal overlay majority in originating source panel on each linked frame. Reviewer restarts after loss.',results=reports)
(folder/'arm-scaled-follow.json').write_text(json.dumps(report,indent=2)+'\n')
print({name:{k:v for k,v in values.items() if k!='frames'} for name,values in reports.items()})
