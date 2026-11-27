"""Show calibrated source and measured joint positions in the same fixed front and side views."""
import argparse
import json
import subprocess
from pathlib import Path
import sys

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
MOTION = HERE.parents[2]/"motiongpt"
sys.path.insert(0,str(MOTION))
from world_reference import PARENTS, SLOTS, calibrated_head, reference, sample

results = json.loads((HERE/"omni-alignment/results-chest0.6.json").read_text())
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--timing",type=Path,help="Compare two controller runs for one take from a timing report")
parser.add_argument("--pair",type=Path,help="Show both sources from a single-configuration timing report")
parser.add_argument("--whole-trials",nargs=2,type=Path,help="Compare two whole_pose_trial output directories")
parser.add_argument("--compare-plan",type=Path,help="Show original and prepared targets against the same physical replay")
parser.add_argument("--take",type=int,default=0)
parser.add_argument("--output",type=Path,default=HERE/"omni-alignment/front-side.mp4")
parser.add_argument("--fps",type=int,choices=(25,50),default=25)
parser.add_argument("--labels",nargs=2,help="Display names for two selected trials")
args=parser.parse_args()
entries=[(r["source"],r["controllers"]["neck_and_chest"]["trial"],f"Take {i+1}") for i,r in enumerate(results)]
if args.timing:
    chosen=json.loads(args.timing.read_text())[args.take]
    entries=[(chosen["source"],r["trial"],"Previous timing" if name=="baseline" else "Source timing") for name,r in chosen["runs"].items()]
    if len(entries)!=2:
        parser.error("A comparison requires two saved trials")
if args.pair:
    entries=[]
    for row in json.loads(args.pair.read_text()):
        trial,=row["runs"].values()
        side=Path(row["source"]).parent.name
        entries.append((row["source"],trial["trial"],side.replace("-"," ").capitalize()))
    if len(entries)!=2:
        parser.error("The paired view requires two sources")
neutral = json.loads((HERE/"omni-alignment/neutral-head.json").read_text())["neutral_ray"]
clips = []
if args.whole_trials:
    entries=[(None,folder,folder.name.replace("-"," ").capitalize()) for folder in args.whole_trials]
if args.compare_plan:
    entries=[(None,args.compare_plan,label) for label in ["Original generated target","Prepared balance target"]]
if args.labels:
    if len(entries)!=2:
        parser.error("Labels require a pair of trials")
    entries=[(source,trial,title) for (source,trial,_),title in zip(entries,args.labels,strict=True)]
for relative,record,label in entries:
    if args.whole_trials or args.compare_plan:
        report=json.loads((record/"report.json").read_text())
        src=Path(report["source"])
        rate=json.loads((src/"generation.json").read_text())["fps"]*report["playback_speed"]
        dt=mj.MjModel.from_xml_path(str(Path(report["rig"])/"actuated_model.xml")).opt.timestep
        with np.load(record/"trajectory.npz") as f:
            t=f["time_s"]
            native=f["load_N"]
            load=native[np.maximum(0,np.rint(t/dt).astype(int)-1)]
            target_key="command" if args.compare_plan and len(clips)==1 else "expected"
            clips.append(((len(f["source_qpos"])-1)/rate,t,f[target_key],f["actual"],load))
        continue
    source = HERE/relative
    trial = MOTION/record
    model = mj.MjModel.from_xml_path(str(trial/"actuated_model.xml"))
    times, target = reference(model,np.load(source/"motion.npz")["positions_y_up"],json.loads((source/"generation.json").read_text())["fps"])
    target[:,13] = calibrated_head(model,target,neutral)
    with np.load(trial/"motion.npz") as f:
        t = f["time_s"]
        measured = f["positions_y_up"][:,SLOTS][...,[0,2,1]]*[1,-1,1]
        load = f["ground_normal_N_left_right_other"]
    clips.append((times[-1],t,sample(times,target,t),measured,load))
np.testing.assert_array_equal(clips[0][1],clips[1][1])
if args.fps==50:
    np.testing.assert_allclose(np.diff(clips[0][1]),.02,atol=1e-8,rtol=0)
font = ImageFont.truetype("DejaVuSans.ttf",16)
gold, aqua = "#ffca72","#5cd6d3"
cmd = ["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","760x670","-r",str(args.fps),"-i","-",
       "-c:v","libx264","-pix_fmt","yuv420p","-crf","18","-movflags","+faststart",str(args.output)]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
    for k in range(0,len(clips[0][1]),50//args.fps):
        image=Image.new("RGB",(760,670),"#17222e")
        draw=ImageDraw.Draw(image)
        draw.text((10,5),"Target on rig" if args.compare_plan else "Generated target on rig",font=font,fill=gold)
        draw.text((214,5),"Measured MuJoCo joints",font=font,fill=aqua)
        draw.text((447,5),f"Session {clips[0][1][k]:.2f} s",font=font)
        for r,(end,t,target,measured,load) in enumerate(clips):
            top=34+314*r
            feet=" + ".join(x for x,n in zip(("left","right","other"),load[k]) if n>0)
            text=f"{entries[r][2]}    Floor load on {feet or 'neither foot'}"
            if (args.whole_trials or args.compare_plan) and k==0:
                text=f"{entries[r][2]}    Initial pose"
            if t[k]>end:
                text+="    Source ended · holding final target"
            draw.text((10,top),text,font=font)
            for col,(axis,title) in enumerate(((0,"Front"),(1,"Side"))):
                cx=190+380*col
                floor=top+286
                draw.line((cx-170,floor,cx+170,floor),fill="#788797")
                draw.text((cx-175,top+32),title,font=font)
                for xyz,color in ((target,gold),(measured,aqua)):
                    points=np.stack([cx+130*xyz[k,:,axis],floor-130*xyz[k,:,2]],axis=1)
                    for j,parent in enumerate(PARENTS[1:],1):
                        draw.line([tuple(points[parent]),tuple(points[j])],fill=color,width=3)
                    for x,y in points:
                        draw.ellipse((x-2,y-2,x+2,y+2),fill=color)
        proc.stdin.write(image.tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError("Alignment preview encoding failed")
