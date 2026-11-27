"""Replay one fixed-mass sweep across all builds with shoulder-relative wrist targets."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
CHAINS = ((0,1,4,7,10),(0,2,5,8,11),(0,3,6,9,12,15),(9,13,16,18,20),(9,14,17,19,21))
COLORS = ("#67cec4","#eda87b","#e8d9bc","#67cec4","#eda87b")


def prepare(row):
    trial = HERE / row["trial"]
    with np.load(trial.parent/"motion.npz") as src, np.load(trial/"motion.npz") as sim:
        source, pose, times = src["positions_y_up"],sim["positions_y_up"],sim["time_s"]
    fps = json.loads((trial.parent/"generation.json").read_text())["fps"]
    lateral = source[0,2]-source[0,1]
    lateral[1] = 0
    lateral /= np.linalg.norm(lateral)
    up = np.array([0.,1.,0.])
    basis = np.stack([lateral,up,np.cross(lateral,up)])
    wrist = pose[:,16:18].copy()
    for start,end in ((16,18),(18,20)):
        bones = (source[:,end:end+2]-source[:,start:start+2]) @ basis.T
        bones = np.column_stack([np.interp(times,np.arange(len(source))/fps,c)
                                 for c in bones.reshape(len(source),6).T]).reshape(len(times),2,3)
        length = np.linalg.norm(pose[:,end:end+2]-pose[:,start:start+2],axis=-1)
        wrist += bones * (length/np.linalg.norm(bones,axis=-1))[:,:,None]
    return np.concatenate([pose,wrist],axis=1)


def render(records, output):
    rows = json.loads(records.read_text())
    command = ["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","960x470",
               "-r","50","-i","-","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",output]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as writer:
        for skill in dict.fromkeys(r["skill"] for r in rows):
            take = {r["build"]:prepare(r) for r in rows if r["skill"]==skill}
            assert len({len(p) for p in take.values()})==1
            for tick in range(len(take["baseline"])):
                frame = Image.new("RGB",(960,470),"#16242f")
                draw = ImageDraw.Draw(frame)
                draw.line((0,421,960,421),fill="#647788")
                for col,build in enumerate(("small","baseline","large")):
                    x,y,z = take[build][tick].T
                    xy = np.column_stack((160+320*col+178*(.94*x+.34*z),421-178*y))
                    for chain,color in zip(CHAINS,COLORS):
                        draw.line([tuple(xy[j]) for j in chain],fill=color,width=5)
                    for u,v in xy[22:]:
                        draw.ellipse((u-5,v-5,u+5,v+5),outline="white",width=2)
                    draw.text((15+320*col,10),build.title()+" rig",fill="white")
                draw.text((15,436),f"{skill}   |   {tick/50:.2f} s   |   White rings show wrist targets relative to the simulated shoulders",fill="white")
                writer.stdin.write(frame.tobytes())
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError("Video encoding failed")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    render(args.suite,args.output)
