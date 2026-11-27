"""Front and side orthographic comparisons in the registered MuJoCo coordinates."""
import json
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image, ImageDraw

here=Path(__file__).resolve().parent
capture=here.parents[3]/"dancecoach/dataset/coverage-v1"
row=next(r for r in json.loads((capture/"shards.json").read_text()) if r["split"]=="train" and r["skill"]=="right-wave" and r["build"]=="baseline")
with np.load(capture/"shards"/row["shard"]/"trajectory.npz") as f:
    source,plan,sim,times=[f[k] for k in ("generated","expected","actual","time_s")]
edges=[(0,1),(0,2),(0,3),(1,4),(2,5),(3,6),(4,7),(5,8),(6,9),(7,10),(8,11),(9,12),(12,13),(9,14),(9,15),(14,16),(15,17),(16,18),(17,19)]
cmd=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","960x540","-r","50","-i","-","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",str(here/"wave-controller-comparison.mp4")]
proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
for i,t in enumerate(times):
    im=Image.new("RGB",(960,540),(18,22,30))
    draw=ImageDraw.Draw(im)
    for panel,(heading,xy) in enumerate([("Front",0),("Side",1)]):
        center=240+480*panel
        draw.text((center-30,10),heading,fill="white")
        draw.line((center-225,483,center+225,483),fill="gray")
        for pose,color,width in [(plan[i],"white",5),(source[i],"orange",3),(sim[i],"cyan",2)]:
            pts=np.column_stack([center+pose[:,xy]*215,483-pose[:,2]*215])
            for a,b in edges:draw.line([tuple(pts[a]),tuple(pts[b])],fill=color,width=width)
    error=100*np.linalg.norm(sim[i]-source[i],axis=-1).max()
    draw.text((12,496),f"Wave   {t:.2f} s (0.4x source tempo)   orange: retargeted generator    white: prepared plan    cyan: actuated MuJoCo",fill="white")
    draw.text((12,516),f"Largest generated-to-simulated joint difference at this frame: {error:.1f} cm",fill="white")
    proc.stdin.write(im.tobytes())
proc.stdin.close()
if proc.wait():raise RuntimeError("ffmpeg failed")
