"""Show every wrist that passed the strictest rule, including identity failures."""
import json
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np
from zipfile import ZipFile,ZIP_DEFLATED

here=Path(__file__).resolve().parent
root=here.parent
site=root.parents[1]/'site/6/ensemble-views/transfer'
dest=site/'confidence'
dest.mkdir(exist_ok=True)
summary=json.loads((site/'wrist-confidence.json').read_text())
table=[]
examples=[]
for rig,folder in [('changed','blender-shared'),('earlier','blender-original')]:
    labels=site/(rig+'-wrist-decisions.json')
    shots={(s['view'],s['tick']):s for s in json.loads((here/(rig+'-inputs.json')).read_text())}
    capture=root/'transfer-scenes/physical-six'/folder
    report=json.loads((capture/'report.json').read_text())
    names=report['joints']
    for rule,score in summary['rigs'][rig]['rules'].items():
        cells=[rig.title(),rule,score['accepted'],score['correct'],score['different_dancers'],score['unresolved'],score['same_dancer_outside_tolerance']]
        table.append('<tr>'+''.join('<td>'+str(c)+'</td>' for c in cells)+'</tr>')
    for i,row in enumerate(json.loads(labels.read_text())):
        if 'Strict geometry' not in row['accepted']:continue
        pair=Image.new('RGB',(1280,480))
        refs=[]
        for v,(view,index,ref) in enumerate(zip(row['views'],row['detection_ids'],row['reference_tracks'])):
            tick=row['tick']
            image=Image.open(capture/view/f'{tick:04}.png').convert('RGB')
            draw=ImageDraw.Draw(image)
            pose=shots[view,tick]['poses'][index]
            wrist=row['wrist']
            x,y=pose[wrist]
            draw.line((x-7,y,x+7,y),fill='yellow',width=2)
            draw.line((x,y-7,x,y+7),fill='yellow',width=2)
            if ref is not None:
                with np.load(capture/(view+'.npz')) as data:
                    frame,=np.flatnonzero(data['ticks']==tick)
                    tx,ty=data['uv_px'][frame,ref,names.index(wrist)]
                draw.ellipse((tx-6,ty-6,tx+6,ty+6),outline='cyan',width=2)
                ref_id=report['tracks'][ref]['id']
            else:ref_id='unresolved'
            refs.append(f'{view}: {ref_id}')
            pair.paste(image,(640*v,0))
        filename=f'{rig}-{i}.jpg'
        pair.save(dest/filename,quality=90)
        verdict='Correct wrist and dancer' if row['accurate'] else 'Different dancers' if row['association']=='different_dancers' else 'Unresolved dancer identity' if row['association']=='unresolved' else 'Wrist outside tolerance'
        examples.append(f'<figure><img src="{filename}" width="1280" height="480" alt="Two camera wrist observations"><figcaption><strong>{verdict}</strong> · {rig} rig · frame {tick} · {wrist.replace("_"," ")} · {" / ".join(refs)} · maximum reprojection error {row["max_reprojection_px"]:.2f} px</figcaption></figure>')
html='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Can two cameras tell when a wrist estimate is wrong?</title><link rel="stylesheet" href="../../../../lab.css"><link rel="stylesheet" href="confidence.css">
<main><a href="../">Six-dancer camera comparison</a><h1>Can two cameras tell when a wrist estimate is wrong?</h1>
<p>The observer paired detected torsos across cameras and reconstructed a wrist from the two pixels. The evaluator checked whether both torsos belonged to the same dancer and the estimate landed within a quarter of that dancer’s arm length. Each layout had 960 possible wrist observations across ten camera pairs.</p>
<p>The first filter allows up to 3 pixels of reprojection error in either view. The second also limits estimated 3D sensitivity to 10 cm under an assumed 2-pixel standard deviation. The strict rule uses 1 pixel and 5 cm. The lab criterion required at least 90% correct among accepted estimates and correct results on at least 10% of all opportunities in each layout. Every rule fell short.</p>
<table><thead><tr><th>Rig</th><th>Rule</th><th>Accepted</th><th>Correct</th><th>Different dancers</th><th>Unresolved identity</th><th>Same dancer, wrist misplaced</th></tr></thead><tbody>'''+''.join(table)+'''</tbody></table>
<h2>All estimates accepted by strict geometry</h2><p>Yellow crosses show predicted wrists. Cyan rings mark the wrist of the reference dancer matched to that view’s torso when available. Two small pixel residuals can still join different dancers.</p>'''+''.join(examples)+'''<p><a href="../wrist-confidence.json">Thresholds and scores</a> · <a href="pair-confidence.zip">Observer inputs, decisions, evaluator results and scripts</a></p></main></html>'''
(dest/'index.html').write_text(html)
(dest/'confidence.css').write_text('figure{margin:1.5rem 0}img{width:100%;height:auto}th,td{text-align:left;padding:.4rem}table{display:block;overflow:auto}\n')
with ZipFile(dest/'pair-confidence.zip','w',ZIP_DEFLATED) as z:
    for p in sorted(here.iterdir()):
        if p.is_file():z.write(p,'pair-confidence/'+p.name)
    for name in ['pair_views.py','reference_assignment.py']:z.write(root/name,name)
    for name in ['wrist-confidence.json','changed-wrist-decisions.json','earlier-wrist-decisions.json']:z.write(site/name,'results/'+name)
assert len(examples)==sum(r['rules']['Strict geometry']['accepted'] for r in summary['rigs'].values())
print(len(examples),'paired examples')
