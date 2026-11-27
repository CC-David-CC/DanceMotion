"""Publish camera landmarks and the source-layer evaluation for the crossing replay."""
import json
from pathlib import Path
import subprocess
from PIL import Image,ImageDraw

here=Path(__file__).resolve().parent
folder=here/'crossing'
dest=here.parents[1]/'site/9'
rows=json.loads((folder/'results.json').read_text())['frames']
events=[]
encoder=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','480x320','-r','10','-i','-',
                          '-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(dest/'crossing.mp4')],stdin=subprocess.PIPE)
for i,row in enumerate(rows):
    image=Image.open(folder/f'{i:03}.jpg').convert('RGB')
    draw=ImageDraw.Draw(image)
    for points in row['candidates']:
        for name,(x,y) in points.items():
            x,y=x*480,y*320
            draw.ellipse([x-3,y-3,x+3,y+3],fill='#60e1cc' if name.startswith('left') else '#ffb867')
    encoder.stdin.write(image.tobytes())
    events.append(dict(id=f'sample-{i}',capture_s=i/10,available_s=i/10,poses_detected=row['detected'],
                       evaluated_shoulder_pixel_owners=[{1:'jumping jacks',2:'plié',None:'unresolved'}[x] for x in row['owners']],
                       transition_into_sample=row['verdict'] if i else 'first sample'))
encoder.stdin.close()
if encoder.wait():raise RuntimeError('video encoding failed')
(dest/'crossing.json').write_text(json.dumps(events,indent=2)+'\n')
