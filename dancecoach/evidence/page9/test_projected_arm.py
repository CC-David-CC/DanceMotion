"""Check the deployed wrist metric on Blender projections and scaled copies."""
import json
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.chrome.service import Service

root = Path(__file__).resolve().parents[2]
options = webdriver.ChromeOptions()
options.add_argument('--headless=new')
options.add_argument('--no-sandbox')
report = {}
with webdriver.Chrome(service=Service('/snap/bin/chromium.chromedriver'), options=options) as browser:
    browser.get('https://arpa.net.ai/dancecoach/9/live/')
    for path in sorted((root/'motiongpt/standing-set/raise-right').glob('*-body*-scaled-gains/blender-views/calibration-and-joints.json')):
        for name, view in json.loads(path.read_text())['views'].items():
            width, height = view['resolution']
            frames = [{joint: [pixels[index][0]/width, pixels[index][1]/height]
                       for joint, index in [('right_shoulder', 17), ('right_elbow', 19), ('right_wrist', 21)]}
                      for pixels in view['pixels']]
            result = browser.execute_async_script("""
                const [frames,w,h,done]=arguments;
                import('./projected-arm.js').then(({projectedArmRise:measure})=>{
                  let maxError=0, valid=0;
                  for(const p of frames){
                    const v=measure(p,'right',w,h);
                    if(v===null) continue;
                    const scaled=Object.fromEntries(Object.entries(p).map(([k,[x,y]])=>
                      [k,[.1+.75*x*w/(2*w),.1+.75*y]]));
                    const u=measure(scaled,'right',2*w,h);
                    if(u===null) continue;
                    valid++;
                    maxError=Math.max(maxError,Math.abs(u-v));
                  }
                  done({valid,frames:frames.length,max_error:maxError,missing:measure({},'right',w,h)});
                });
            """, frames, width, height)
            assert result['valid'] >= .9*len(frames) and result['max_error'] < 1e-10 and result['missing'] is None, result
            report[f'{path.parents[1].name}/{name}'] = result
assert len(report) >= 4
Path(__file__).with_name('projected-arm-scale.json').write_text(json.dumps(report, indent=2)+'\n')
