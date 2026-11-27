"""Fixed side view, world height and forward displacement in meters."""
from pathlib import Path
import json
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

folder = Path(__file__).resolve().parent
source = np.load(folder/'motion.npz')['posed_joints']
trial = np.load(folder/'actuated/motion.npz')
actual = trial['positions_y_up']
parents = json.loads((folder/'skeleton.json').read_text())['parents']
target_edges = [(p, j) for j,p in enumerate(parents) if p >= 0]
chains = ((0,1,4,7,10),(0,2,5,8,11),(0,3,6,9,12,15),(9,13,16,18,20),(9,14,17,19,21))
actual_edges = [(a,b) for chain in chains for a,b in zip(chain,chain[1:])]
font = ImageFont.truetype('DejaVuSans.ttf',18)
cmd = ['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x560',
       '-r','20','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(folder/'comparison.mp4')]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc:
    for i,t in enumerate(trial['time_s']):
        frame = t*30
        if frame > len(source)-1:
            break
        j = int(frame)
        target = source[j] + (frame-j)*(source[min(j+1,len(source)-1)]-source[j])
        im = Image.new('RGB',(1280,560),'#192735')
        draw = ImageDraw.Draw(im)
        for pose,edges,x,baseline,color,title in [
            (target,target_edges,target[:,2]-source[0,0,2],244,'#80dfcd','Kimodo target'),
            (actual[i],actual_edges,-actual[i,:,2],510,'#f9b178','MuJoCo under gravity')]:
            draw.text((18,baseline-226),title,font=font,fill=color)
            draw.line((0,baseline,1280,baseline),fill='#8399a4')
            for m in range(-1,11):
                px=145+100*m
                draw.text((px,baseline+3),f'{m} m',font=font,fill='#acb8c1')
            points=list(zip(145+100*x,baseline-100*pose[:,1]))
            for a,b in edges:
                draw.line((points[a],points[b]),fill=color,width=4)
        loads=trial['ground_normal_N_left_right_other'][i]
        draw.text((600,282),f'{t:.2f} s    Ground load (N)    Left {loads[0]:.0f}    Right {loads[1]:.0f}    Other {loads[2]:.0f}',font=font,fill='white')
        enc.stdin.write(im.tobytes())
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError('Encoding failed')
