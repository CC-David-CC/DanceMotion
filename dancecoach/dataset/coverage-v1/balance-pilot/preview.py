"""Draw measured 50 Hz joint paths and sampled floor contact for the three physical builds."""
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image,ImageDraw,ImageFont

HERE=Path(__file__).resolve().parent
motion=HERE.parents[2]/'motiongpt'
edges=((0,1,4,7,10),(0,2,5,8,11),(0,3,6,9,12,15),(9,16,18,20),(9,17,19,21))
font=ImageFont.truetype("DejaVuSans.ttf",17)
trials=[]
for build in ('small','baseline','large'):
    row,=[r for r in json.loads((HERE/'physics-check.json').read_text()) if r['build']=='mri-'+build]
    with np.load(motion/row['physics']['trial']/'motion.npz') as f:
        xyz=f['positions_y_up']
        # Fixed three-quarter projection, same metre scale for all builds and times.
        px=(175+139*(.8*xyz[:,:,0]+.6*xyz[:,:,2])).round().astype(int)
        py=(340-139*xyz[:,:,1]).round().astype(int)
        trials.append((build,px,py,f['time_s'],f['ground_normal_N_left_right_other']))
for trial in trials:
    np.testing.assert_array_equal(trial[3],trials[0][3])
out=HERE/'same-target-three-bodies.mp4'
cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1080x390','-r','25','-i','-',
     '-c:v','libx264','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(out)]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
    for t in range(0,len(trials[0][3]),2):
        img=Image.new('RGB',(1080,390),'#16212d')
        d=ImageDraw.Draw(img)
        for j,(build,px,py,times,loads) in enumerate(trials):
            left=j*360
            d.text((left+12,10),f'{build.capitalize()}   {times[t]:.2f} s',font=font)
            d.line((left+4,340,left+356,340),fill='#d6e2ec',width=2)
            for chain in edges:
                points=[(left+int(px[t,k]),int(py[t,k])) for k in chain]
                d.line(points,fill='#71d6dc',width=4)
                for x,y in points:
                    d.ellipse((x-3,y-3,x+3,y+3),fill='#dfefff')
            contact=loads[t]>0
            feet=['left foot','right foot','other body contact']
            d.text((left+12,352),' + '.join(foot for foot,c in zip(feet,contact) if c) or 'No floor load',
                   font=font,fill='#ffc789')
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError('Video encoding failed')
