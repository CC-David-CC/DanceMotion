"""Render the Page 9 crop-search measurements over the two distant copies."""
import json
import subprocess
from pathlib import Path
from PIL import Image,ImageDraw

here=Path(__file__).resolve().parent
folder=here/'raise-scale/edge-both'
site=here.parents[1]/'site/9'
samples=json.loads((folder/'observations.json').read_text())
rows=[]
video=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
                        '-s','480x360','-r','10','-i','-','-c:v','libx264','-pix_fmt','yuv420p',
                        '-movflags','+faststart',str(site/'edges.mp4')],stdin=subprocess.PIPE)
for i,sample in enumerate(samples):
    image=Image.open(folder/f'{i+1:02}.jpg').convert('RGB')
    draw=ImageDraw.Draw(image)
    panels=[]
    poses=sample.get('candidates',[sample['points']] if sample['detected_up_to_two']==1 else [])
    for points in poses:
        shoulders=[points.get(side+'_shoulder') for side in ('left','right')]
        panel='unresolved'
        if all(shoulders):
            for name,start in [('left',16),('right',304)]:
                if all(start<=480*p[0]<start+160 and 120<=360*p[1]<240 for p in shoulders):
                    panel=name
        panels.append(panel)
        for side,color in [('left','#3ff8ff'),('right','#ffce45')]:
            for joint in ('shoulder','elbow','wrist'):
                if (p:=points.get(side+'_'+joint)):
                    x,y=p[0]*480,p[1]*360
                    draw.ellipse((x-2,y-2,x+2,y+2),fill=color)
    rows.append(dict(id=f'frame-{i+1}',capture_s=i/10,available_s=i/10,
                     detected_poses=len(poses),shoulder_panels=panels))
    video.stdin.write(image.tobytes())
video.stdin.close()
assert video.wait()==0 and len(rows)==30
(site/'edges.json').write_text(json.dumps(rows,indent=2)+'\n')
