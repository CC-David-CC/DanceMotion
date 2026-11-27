"""Render a synchronized source and actuated replay from one audited DART trial."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont

from omni_alignment import HERE
from world_reference import PARENTS


def render(folder,output):
    info=json.loads((folder/'report.json').read_text())
    with np.load(folder/'trajectory.npz') as f:
        ticks,source,actual=f['time_s'],f['generated'],f['actual']
    action=Path(info['source']).parent.name
    font=ImageFont.truetype('DejaVuSans.ttf',17)
    command=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','25','-i','-',
             '-c:v','libx264','-pix_fmt','yuv420p','-crf','18','-movflags','+faststart',str(output)]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as process:
        for i in range(0,len(ticks),2):
            img=Image.new('RGB',(960,540),'#101925')
            d=ImageDraw.Draw(img)
            d.text((18,12),f'{action.replace("-"," ").capitalize()}    {ticks[i]:.2f} s',font=font)
            for panel,(motion,name,color) in enumerate([(source,'DART target on rig','#ffbf70'),(actual,'MuJoCo motion','#6cdbcd')]):
                left=panel*480
                d.text((left+18,48),name,font=font,fill=color)
                for col,(axis,view) in enumerate([(0,'Front'),(1,'Side')]):
                    mid=left+120+240*col
                    floor=440
                    pix=np.stack([mid+172*motion[i,:,axis],floor-172*motion[i,:,2]],axis=1)
                    d.line((mid-115,floor,mid+115,floor),fill='#71818e')
                    # Clip strokes to each panel when the simulated dancer travels.
                    layer=Image.new('RGBA',(235,362))
                    painter=ImageDraw.Draw(layer)
                    local=pix-[mid-117,80]
                    for j,parent in enumerate(PARENTS[1:],1):
                        painter.line([tuple(local[parent]),tuple(local[j])],fill=color,width=3)
                    x,y=local[19]
                    painter.ellipse([x-5,y-5,x+5,y+5],fill='#ffffff')
                    img.paste(layer,(mid-117,80),layer)
                    d.text((mid-23,floor+10),view,font=font)
            d.text((18,501),'White dot marks the right wrist',font=font,fill='#cee1eb')
            process.stdin.write(img.tobytes())
        process.stdin.close()
        if process.wait():raise RuntimeError('Video encoding failed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    render(args.folder,args.output)
