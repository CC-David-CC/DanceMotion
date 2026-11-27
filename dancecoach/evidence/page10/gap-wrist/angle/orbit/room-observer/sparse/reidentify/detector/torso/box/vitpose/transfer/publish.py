"""Publish only the frozen bilateral suggestions for the two unmarked review clips."""
from pathlib import Path
import hashlib,json
here=Path(__file__).resolve().parent
directory=here/'detected'
src=directory/'frozen.json'
rows=json.loads(src.read_text())
model=json.loads((directory/'detections.json').read_text())
views={(r['take'],r['appearance'],r['view'],r['tick']):r for r in model['rows']}
site=here.parents[12]/'site/10/wrist-track'
for take in ('wave914small','right912small'):
    samples={}
    for r in rows:
        if (r['take'],r['appearance'],r['method'])!=(take,'room','arm_torso') or r['world_m'] is None:continue
        chosen=next(c for c in r['candidates'] if c['world_m']==r['world_m'])
        pair=[]
        for side,view in zip(chosen['sides'],('front','oblique')):
            detection=views[take,'room',view,r['tick']]
            assert detection['sha256']==hashlib.sha256((site/take/view/f"{r['tick']}.jpg").read_bytes()).hexdigest()
            pair.append(detection['supplied'][0]['keypoints'][9+side])
        samples[r['tick']]=pair
    (site/take/'suggestions.json').write_text(json.dumps(dict(producer='ViTPose base / detector box / arm-torso stereo',
        frozen_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),samples=samples),separators=(',',':'))+'\n')
    print(take,len(samples),sorted(samples)[:4])
