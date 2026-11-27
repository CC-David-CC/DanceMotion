"""Publish observer-only interval retrieval and a two-panel measurement replay."""
from itertools import groupby
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
from PIL import Image,ImageDraw

here=Path(__file__).resolve().parent
root=here.parents[1]
scene=root/'crossing-scenes/orbit-two/blender-shared'
dest=root.parents[1]/'site/7/crossing/fixed-view'
shots={(s['tick'],s['view']):s for s in json.loads((here.parent/'dense-inputs.json').read_text())}
rows=json.loads((here/'dense-decisions.json').read_text())
assert {r['track'] for r in rows}=={1}
by_tick={r['tick']:r for r in rows}
events=[]
for state,it in groupby(range(101),lambda t:by_tick.get(t,{}).get('state','missing')):
    ticks=list(it)
    first,last=ticks[0],ticks[-1]
    events.append(dict(id=f'e{len(events)+1}',track=1,state=state,start_s=first/50,end_s=last/50,
                       label={'fixed':'Fixed view only','stereo':'Two views','missing':'No track observation'}[state]))
record=dict(events=events,session='fixed-view-crossing',producer='causal fixed-view torso tracker v1',
            units='seconds on the video clock; intervals include their last sampled frame',sample_rate_hz=50)
(dest/'observations.json').write_text(json.dumps(record,indent=2)+'\n')
proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x480','-framerate','50','-i','-','-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(dest/'observed.mp4')],stdin=subprocess.PIPE)
for tick in range(101):
    row=by_tick.get(tick)
    both=Image.new('RGB',(1280,480))
    for i,v in enumerate(['front','orbit']):
        im=Image.open(scene/v/f'{tick:04}.png').convert('RGB')
        draw=ImageDraw.Draw(im)
        index=row[v] if row else None
        if index is not None:
            pose=shots[tick,v]['poses'][index]
            pts=[p for k,p in pose.items() if k.endswith(('hip','shoulder'))]
            x,y=np.mean(pts,axis=0)
            draw.ellipse((x-6,y-6,x+6,y+6),outline='yellow',width=2)
            draw.text((x+8,y),'Track 1',fill='yellow',stroke_width=2,stroke_fill='black')
        draw.text((7,7),f'{v} · {tick/50:.2f} s',fill='white',stroke_width=2,stroke_fill='black')
        both.paste(im,(640*i,0))
    proc.stdin.write(both.tobytes())
proc.stdin.close()
assert proc.wait()==0
with ZipFile(dest/'observer.zip','w',ZIP_DEFLATED) as z:
    for f in sorted(here.iterdir()):
        if f.is_file():z.write(f,'crossing/fixed-view/'+f.name)
    for mode in ('dense','sparse','perfect'):
        for suffix in ('inputs','decisions'):
            f=here.parent/f'{mode}-{suffix}.json'
            z.write(f,'crossing/'+f.name)
    for f in [root/'pair_views.py',root/'reference_assignment.py']:z.write(f,f.name)
