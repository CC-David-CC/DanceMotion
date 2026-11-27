"""Publish the verified identity switch with the two source views at both instants."""
from collections import defaultdict
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED,ZipFile
from PIL import Image,ImageDraw

here=Path(__file__).resolve().parent
root=here.parent
out=root.parents[1]/'site/7/stereo-tracks'
scores=json.loads((out/'scores.json').read_text())
rows=json.loads((out/'earlier.json').read_text())
inputs={(s['tick'],s['view']):s for s in json.loads((here/'earlier-inputs.json').read_text())}
groups=defaultdict(list)
for r in rows:
    if r['track'] is not None:groups[tuple(r['views']),r['track']].append(r)
pairs=[(a,b) for history in groups.values() for a,b in zip(history,history[1:]) if a['outcome']==b['outcome']=='same' and a['reference_ids'][0]!=b['reference_ids'][0]]
assert len(pairs)==1
captions=[]
for step,r in enumerate(pairs[0]):
    views=r['views']
    composite=Image.new('RGB',(1280,480))
    for j,(view,idx) in enumerate(zip(views,r['detections'])):
        shot=inputs[r['tick'],view]
        im=Image.open(root/'transfer-scenes/physical-six/blender-original'/view/f"{r['tick']:04}.png").convert('RGB')
        pen=ImageDraw.Draw(im)
        for k,p in shot['poses'][idx].items():
            if k.endswith(('hip','shoulder')):
                x,y=p
                pen.ellipse((x-4,y-4,x+4,y+4),outline='yellow',width=2)
        composite.paste(im,(640*j,0))
    composite.save(out/f'switch-{step}.jpg',quality=92)
    captions.append(f'''<figure><img src="switch-{step}.jpg" width="1280" height="480" alt="Two camera images with selected torso landmarks circled"><figcaption>{shot['time_s']:.2f} s · {views[0]} and {views[1]} · estimated track {r['track']} · both views match {r['reference_ids'][0]}</figcaption></figure>''')
table=[]
for scene,score in scores.items():
    for method,row in score['methods'].items():
        cells=[scene,method,score['opportunities'],row['reported'],row['correct'],row['different'],row['unresolved']]
        table.append('<tr>'+''.join('<td>'+str(x)+'</td>' for x in cells)+'</tr>')
(out/'index.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Does the same track follow the same dancer?</title><link rel="stylesheet" href="../../lab.css"><link rel="stylesheet" href="tracks.css"><main><a href="../">Several dancers</a><h1>Does the same track follow the same dancer?</h1><p>In this sequence both cameras agree on the dancer at each instant. The tracker nevertheless carries its identifier onto another dancer. Yellow rings mark the torso detections it chose.</p>'''+''.join(captions)+'''<h2>Accuracy and coverage</h2><p>Each row counts dancer observations across eight sampled instants and ten camera pairs. A correct association needs both torso detections to match the same reference dancer. The upright check uses a reconstructed torso between 20 and 85 cm long. The repeat check requires a second observation close to the previous position. Each track belongs to one camera pair.</p><table><thead><tr><th>Scene or rig</th><th>Method</th><th>Opportunities</th><th>Reported</th><th>Correct</th><th>Different dancers</th><th>Unresolved</th></tr></thead><tbody>'''+''.join(table)+'''</tbody></table><p><a href="scores.json">Scores and identity-switch counts</a> · <a href="tracks.zip">Download observer inputs, decisions, protocol and scripts</a></p></main></html>''')
(out/'tracks.css').write_text('figure{margin:1rem 0}img{width:100%;height:auto}table{display:block;overflow:auto}th,td{padding:.35rem;text-align:left}\n')
with ZipFile(out/'tracks.zip','w',ZIP_DEFLATED) as z:
    for p in here.glob('*'):
        if p.is_file():z.write(p,'temporal-id/'+p.name)
    for n in ('pair_views.py','reference_assignment.py'):z.write(root/n,n)
    for p in out.glob('*.json'):z.write(p,'results/'+p.name)
print(captions)
