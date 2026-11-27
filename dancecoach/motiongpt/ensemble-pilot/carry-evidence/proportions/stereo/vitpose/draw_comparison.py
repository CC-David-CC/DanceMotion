"""Render evaluator-only evidence at the first previously failed instant in each fixture."""
import json
import sys
from PIL import Image,ImageDraw
import numpy as np
from pair import here,root,TORSO,torsos
sys.path.insert(0,str(here.parents[1]))
from reference_cases import CASES,score_inputs

rows={(r['case'],r['tick'],r['view']):r for r in json.loads((here/'predictions.json').read_text())['rows']}
boxes={(r['case'],r['tick'],r['view']):r['boxes'] for r in json.loads((here/'boxes.json').read_text())}
failures=json.loads((here.parent/'geometry-diagnostic.json').read_text())
sheet=Image.new('RGB',(960,710),'#14171a')
canvas=ImageDraw.Draw(sheet)
for n,entry in enumerate(CASES):
    case,_,_,scene,_=entry
    shots,refs,anchors,_=score_inputs(*entry)
    r=failures[case]['rows'][0]
    t=r['tick']
    person=anchors[r['track']][1]
    folder=root/scene/'blender-shared'
    names=json.loads((folder/'report.json').read_text())['joints']
    for j,v in enumerate(('front','orbit')):
        i=next(k for k,p in refs[t,v].items() if p==person)
        original=next(s['poses'][i] for s in shots if s['tick']==t and s['view']==v)
        update=torsos(rows[case,t,v])[i]
        with np.load(folder/(v+'.npz')) as data:
            target=dict(zip(TORSO,data['uv_px'][t,person,[names.index(k) for k in TORSO]],strict=True))
        with Image.open(folder/v/f'{t:04d}.png') as im:
            panel=im.convert('RGB')
        draw=ImageDraw.Draw(panel)
        x,y,w,h=boxes[case,t,v][i]
        draw.rectangle((x,y,x+w,y+h),outline='white')
        for pose,color in [(target,'cyan'),(original,'yellow'),(update,'magenta')]:
            for key in TORSO:
                if key not in pose:
                    continue
                px,py=pose[key]
                draw.ellipse((px-4,py-4,px+4,py+4),outline=color,width=2)
        # Show the crop and its immediate neighbors at native resolution.
        cx,cy=x+w/2,y+h/2
        left=max(0,min(panel.width-480,int(cx)-240))
        top=max(0,min(panel.height-285,int(cy)-142))
        sheet.paste(panel.crop((left,top,left+480,top+285)),(480*j,350*n+35))
        canvas.text((480*j+10,350*n+10),f'{case} | {v} camera | frame {t}',fill='white')
    canvas.text((10,350*n+328),'White: model crop    Cyan: target    Yellow: original pose    Magenta: ViTPose',fill='white')
sheet.save(here/'crossing-comparison.png')
