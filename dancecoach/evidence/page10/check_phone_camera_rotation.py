"""Replay reserved, identical poses through the deployed phone measurement at two camera angles."""
from phone_frame_encoder import encode_phone_frame
import json
from collections import Counter
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.chrome.service import Service

from replay_pose_service import infer

here = Path(__file__).resolve().parent
bank = here.parents[1] / "motiongpt/standing-set/clearance-bank/reserved-raises"
output = here / "phone-camera-rotation"
output.mkdir(exist_ok=True)
options = webdriver.ChromeOptions()
options.add_argument("--headless=new")
options.add_argument("--no-sandbox")

with webdriver.Chrome(service=Service("/snap/bin/chromium.chromedriver"), options=options) as browser:
    browser.get("about:blank")
    records = {}
    for layout, folder in [("original", bank / "original-rig"), ("rotated", bank)]:
        manifest = json.loads((folder / "images.json").read_text())
        images = []
        for key, frame in manifest.items():
            source = folder / frame["clip"] / "capture" / frame["view"] / f"{frame['tick']:04}.png"
            data = encode_phone_frame(browser, source)
            (output / (key + ".jpg")).write_bytes(data)
            images.append(data)
        poses = infer(images)
        for key, pose in zip(manifest, poses, strict=True):
            assert pose['size'] == [480, 360] and 'producer' in pose
            records[key] = dict(layout=layout, pose=pose)
    browser.get("https://arpa.net.ai/dancecoach/9/live/")
    measurements = browser.execute_async_script("""
        const [records,done]=arguments;
        import('./projected-arm.js').then(({projectedArmRise}) => done(records.map(({pose}) =>
            Object.fromEntries(['left','right'].map(side =>
                [side, projectedArmRise(pose.detected_up_to_two===1?pose.points:{},side,...pose.size)])))));
    """, list(records.values()))
    for item, arms in zip(records.values(), measurements, strict=True):
        item['arms'] = arms

(output / "frozen.json").write_text(json.dumps(records) + "\n")
records = json.loads((output / "frozen.json").read_text())
rows = []
for ref in json.loads((bank / "view-change.json").read_text())['rows']:
    row = {key: ref[key] for key in ('clip','view','source_tick','side','reference_change')}
    for layout in ('original','rotated'):
        item = records[ref[layout]['image_key']]
        assert item['layout'] == layout
        row[layout] = item['arms'][ref['side']]
    row['observed_change'] = None if None in (row['original'],row['rotated']) else row['rotated']-row['original']
    rows.append(row)
paired = [r for r in rows if r['observed_change'] is not None]
summary = dict(total=len(rows), paired=len(paired),
               over_0_1=sum(abs(r['observed_change']) > .1 for r in paired),
               largest=max(paired,key=lambda r:abs(r['observed_change']),default=None),
               layouts={})
for layout in ('original','rotated'):
    items = [r for r in records.values() if r['layout']==layout]
    summary['layouts'][layout] = dict(images=len(items), pose_counts=Counter(r['pose']['detected_up_to_two'] for r in items),
                                       arms=sum(r[layout] is not None for r in rows))
(output / "scores.json").write_text(json.dumps(dict(summary=summary,rows=rows),indent=2)+"\n")
print(json.dumps(summary,indent=2))
