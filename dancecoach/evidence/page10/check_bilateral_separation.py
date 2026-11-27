"""Screen named wrist calls using only direct and reflected RGB wrist proposals."""
from pathlib import Path
import json
import numpy as np

root = Path(__file__).resolve().parent/'phone-camera-rotation'
bank = root.parents[2]/'motiongpt/standing-set/clearance-bank'
reserved = bank/'reserved-raises'
sets = {'prior':(root/'vitpose',{'original':reserved/'original-rig','rotated':reserved}),
        'body':(root/'body-transfer/vitpose',{'body-transfer':bank/'body-transfer'}),
        'open':(root/'open-arms-5hz/vitpose',{'open-arms-5hz':bank/'open-arms-5hz'})}
read = lambda p: json.loads(p.read_text())
out = root/'bilateral-separation'
out.mkdir(exist_ok=True)
decisions = []
for name,(folder,layouts) in sets.items():
    poses = {(r['case'],r['view']):r['poses'][0] for r in read(folder/'frozen.json')['rows']}
    keys = {(layout,r['clip'],r['tick'],r['view']):k for layout,base in layouts.items()
            for k,r in read(base/'images.json').items()}
    for row in read(folder/'stereo-frozen.json'):
        geo = row['screened']
        learned = row['learned_height_arm_lengths']
        if geo is None or learned is None or (geo['height_m']>0)!=(learned>0):
            continue
        views = []
        for view in ('front','orbit'):
            key = keys[row['layout'],row['clip'],row['tick'],view]
            direct,mirror = [poses[key,m] for m in ('direct','reflected')]
            if min(direct['scores'][9:11]+mirror['scores'][9:11])<.2:
                views.append(dict(distinct=False))
                continue
            a = np.array(direct['points'][9:11])
            b = np.array(mirror['points'][9:11])[::-1].copy()
            b[:,0] = 479-b[:,0]
            # Use both branches' disagreement as a radius around each wrist midpoint.
            mid = (a+b)/2
            radii = np.linalg.norm(a-b,axis=1)/2
            gap = float(np.linalg.norm(mid[0]-mid[1])-radii.sum())
            # One sender pixel on either side allows for landmark quantization.
            views.append(dict(distinct=gap>2,gap_px=gap))
        decisions.append(dict(dataset=name,layout=row['layout'],clip=row['clip'],tick=row['tick'],
                              side=row['side'],views=views,supported=all(v['distinct'] for v in views)))
(out/'frozen.json').write_text(json.dumps(decisions,indent=2)+'\n')
decisions = read(out/'frozen.json')
report = {}
for name,(folder,_) in sets.items():
    references = {(r['layout'],r['clip'],r['tick'],r['side']):r for r in read(folder/'stereo-scores.json')['rows']}
    cases = []
    for d in (d for d in decisions if d['dataset']==name):
        ref = references[d['layout'],d['clip'],d['tick'],d['side']]
        assert ref['agrees']
        cases.append(dict(**d,correct_side=ref['screened']['nearer_correct'],ref_m=ref['actual_m'],
                          estimated_m=ref['screened']['height_m']))
    kept = [d for d in cases if d['supported']]
    report[name] = dict(total=len(cases),wrong_before=sum(not d['correct_side'] for d in cases),
                        retained=len(kept),wrong_retained=sum(not d['correct_side'] for d in kept),
                        wrong_rows=[d for d in cases if not d['correct_side']])
(out/'scores.json').write_text(json.dumps(report,indent=2)+'\n')
for name,r in report.items():
    print(name,{k:v for k,v in r.items() if k!='wrong_rows'})
    if name=='open':
        for w in r['wrong_rows']:print(w['tick'],w['side'],w['views'])

# Display the first erroneous named-wrist report with both sets of RGB proposals.
from PIL import Image,ImageDraw,ImageFont

case = report['open']['wrong_rows'][0]
folder,layouts = sets['open']
manifest = read(layouts[case['layout']]/'images.json')
poses = {(r['case'],r['view']):r['poses'][0] for r in read(folder/'frozen.json')['rows']}
panel = Image.new('RGB',(960,410),'#19252b')
font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
draw = ImageDraw.Draw(panel)
for col,view in enumerate(('front','orbit')):
    key, = [k for k,r in manifest.items() if r['tick']==case['tick'] and r['view']==view and r['clip']==case['clip']]
    with Image.open(folder.parent/(key+'.jpg')) as image:
        panel.paste(image,(col*480,0))
    for side,color in enumerate(('cyan','#ffac42')):
        for mode in ('direct','reflected'):
            pose = poses[key,mode]
            x,y = pose['points'][9+(side if mode=='direct' else 1-side)]
            x = col*480+(x if mode=='direct' else 479-x)
            if mode=='direct':
                draw.ellipse((x-6,y-6,x+6,y+6),outline=color,width=2)
            else:
                draw.line((x-6,y,x+6,y),fill=color,width=2)
                draw.line((x,y-6,x,y+6),fill=color,width=2)
    gap = case['views'][col]['gap_px']
    draw.text((col*480+8,362),f"{view.capitalize()} camera    Separation margin {gap:.1f} px",font=font)
draw.text((8,386),'Cyan: left wrist    Orange: right wrist    Ring: direct estimate    Cross: reflected estimate',font=font)
panel.save(root.parents[2]/'site/10/wrist-track/bilateral-wrists.png')
