"""The coach receives visitor-selectable fixed-view observations and estimated intervals only."""
import json,subprocess
from itertools import groupby
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
from PIL import Image,ImageDraw
here=Path(__file__).resolve().parent
root=here.parent
out=root.parents[1]/'site/7/travel'
scene=root/'travel-scenes/travel-two'
cap=scene/'blender-shared'
inputs={(s['tick'],s['view']):s for s in json.loads((here/'inputs.json').read_text())}
fixed=json.loads((here/'fixed.json').read_text())
anchors={}
states={}
proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x480','-framerate','50','-i','-','-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'observed.mp4')],stdin=subprocess.PIPE)
for tick in range(101):
    canvas=Image.new('RGB',(1280,480))
    for i,v in enumerate(['front','orbit']):
        image=Image.open(cap/v/f'{tick:04}.png').convert('RGB')
        pen=ImageDraw.Draw(image)
        for j,pose in enumerate(inputs[tick,v]['poses']):
            pts=[p for k,p in pose.items() if k.endswith(('hip','shoulder'))]
            if len(pts)<3:continue
            x,y=np.mean(pts,axis=0)
            row=next((r for r in fixed if r['tick']==tick and r[v]==j),None)
            if v=='front':
                key=f'f{tick}d{j}'
                anchors[key]=dict(id=key,label=f'Fixed camera #{j+1}',start_s=tick/50,frame=tick,number=j+1,
                                  track=row['track'] if row else None,x_px=round(x,1),y_px=round(y,1))
            if row:states.setdefault(row['track'],{})[tick]=row['state']
            text=(f'#{j+1}' if v=='front' else '')+(f' T{row["track"]}' if row else '')
            if text:
                pen.ellipse((x-5,y-5,x+5,y+5),outline='yellow',width=2)
                pen.text((x+6,y-8),text,fill='yellow',stroke_width=2,stroke_fill='black')
        pen.text((8,8),f'{v} · {tick/50:.2f} s',fill='white',stroke_width=2,stroke_fill='black')
        canvas.paste(image,(640*i,0))
    proc.stdin.write(canvas.tobytes())
proc.stdin.close();assert proc.wait()==0
events=[]
for track,lookup in states.items():
    for state,samples in groupby(range(101),key=lookup.get):
        ticks=list(samples)
        if state is None:continue
        a,b=ticks[0],ticks[-1]
        events.append(dict(id=f't{track}f{a}',label=f'Track {track} · '+('two views' if state=='stereo' else 'fixed only'),
                           first=a,last=b,start_s=a/50,end_s=b/50,state=state,track=track))
(out/'observations.json').write_text(json.dumps(dict(anchors=anchors,intervals=events),separators=(',',':'))+'\n')
with ZipFile(out/'travel.zip','w',ZIP_DEFLATED) as z:
    for directory in [scene,here,root/'travel-observer']:
        for p in sorted(directory.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(root))
    for p in [root/'pair_views.py',root/'reference_assignment.py',root/'temporal-id/observe.py',root/'temporal-id/protocol.json',root/'crossing/fixed-view/observe.py',root/'crossing/fixed-view/protocol.json']:
        z.write(p,p.relative_to(root))
    z.write(out/'evaluation.json','evaluation.json')
print(len(anchors),len(events))
