"""Show the marks used at the instant each diagonal-view initialization took effect."""
import json
from pathlib import Path
from PIL import Image,ImageDraw
here=Path(__file__).resolve().parent
def load(p):return json.loads(p.read_text())
scene=here.parent/'placement'
poses={(r['case'],r['tick'],r['view']):r['poses'] for r in load(scene/'carry/predictions.json')['rows']}
sheet=Image.new('RGB',(1280,620),'#1f2530')
for row,(method,suffix) in enumerate([('Stereo observations',''),('Stereo plus floor agreement','-floor')]):
    ev=load(here/('diagonal'+suffix+'.json'))['events']['wave']
    s=ev['evidence'][-1];t=s['tick']
    result=load(here/('scores'+suffix+'.json'))['diagonal_wave']
    for col,v in enumerate(('front','orbit')):
        with Image.open(scene/'wave'/v/f'{t:04d}.png') as src:im=src.convert('RGB')
        draw=ImageDraw.Draw(im)
        for k,pair in zip(('A','B'),s['pairs'],strict=True):
            pose=poses['wave',t,v][pair[col]]
            color='#00ffff' if k=='A' else '#ffdb49'
            pts=[pose['points'][i] for i in [5,6,11,12]]
            for x,y in pts:draw.ellipse((x-3,y-3,x+3,y+3),outline=color,width=2)
            x,y=pts[0];draw.text((x+5,y-16),k,fill=color,stroke_width=1,stroke_fill='black')
        sheet.paste(im.crop((0,50,640,300)),(col*640,row*310+35))
        canvas=ImageDraw.Draw(sheet)
        canvas.text((col*640+8,row*310+9),f'{method} | {v if col==0 else "diagonal"} camera | {t/50:.2f} s',fill='white')
        labels=[]
        for k in ('A','B'):
            identity=result['evidence_identities'][k][-1][col]
            labels.append(f"{k}: "+('unresolved' if identity is None else ['raising dancer','waving dancer'][identity]))
        canvas.text((col*640+8,row*310+289),'Evaluator: '+', '.join(labels),fill='white')
sheet.save(here/'wave-initialization.png')
