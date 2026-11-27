"""Compare common-clock source and realized rig landmarks; render the closest balanced replay."""
import json
import subprocess
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
MOTION = HERE.parents[2]/"motiongpt"
sys.path.insert(0, str(MOTION))
from world_reference import BODIES, PARENTS, SLOTS, reference, sample

rows = json.loads((HERE/"omni-balance-qualification.json").read_text())["trials"]
rows = [row for row in rows if row["balance_action_pass"]]
best = min(rows, key=lambda row: row["source_world_peak_error_m"])
summary = []
for row in rows:
    folder = MOTION/row["trial"]
    model = mj.MjModel.from_xml_path(str(folder/"actuated_model.xml"))
    raw = np.load(HERE.parents[2]/row["source"]/"motion.npz")["positions_y_up"]
    report = json.loads((folder/"report.json").read_text())
    t, target = reference(model, raw, report["source_hz"])
    with np.load(folder/"motion.npz") as f:
        ticks = f["time_s"]
        actual = f["positions_y_up"][:,SLOTS][...,[0,2,1]]*[1,-1,1]
        loads = f["ground_normal_N_left_right_other"]
    expected = sample(t, target, ticks)
    error = np.linalg.norm(actual - expected, axis=2)
    def peak(indices):
        frame, joint = np.unravel_index(error[indices].argmax(), error[indices].shape)
        return dict(joint=BODIES[joint], time_s=ticks[indices[frame]], metres=error[indices[frame],joint])
    summary.append(dict(trial=row["trial"], source_duration_s=t[-1], replay_duration_s=ticks[-1],
                        peak=peak(np.arange(len(ticks))), within_source_time=peak(np.where(ticks<=t[-1])[0]),
                        initial_peak_m=error[0].max(), final_peak_m=error[-1].max()))
    if row == best:
        panels = (expected, actual)
        video_ticks = ticks
        video_loads = loads
        source_end = t[-1]
(HERE/"omni-comparison.json").write_text(json.dumps(summary, indent=2)+"\n")
out = HERE/"omni-balance-comparison.mp4"
font = ImageFont.truetype("DejaVuSans.ttf", 17)
cmd = ["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","720x396","-r","25",
       "-i","-","-c:v","libx264","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(out)]
with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
    for k in range(0,len(video_ticks),2):
        frame = Image.new("RGB", (720,396), "#16212d")
        draw = ImageDraw.Draw(frame)
        for i, joints in enumerate(panels):
            x,y,z = joints[k].T
            px = 180+360*i+145*(.91*x+.41*y)
            py = 340-145*z
            draw.text((i*360+12,10), ["OmniControl target on rig","MuJoCo replay"][i], font=font)
            draw.line((360*i+5,340,360*i+355,340), fill="#b7bec9")
            for j in range(1,len(PARENTS)):
                p = PARENTS[j]
                draw.line((px[p],py[p],px[j],py[j]), fill=["#ffc789","#71d6dc"][i], width=4)
            for u,v in zip(px,py):
                draw.ellipse((u-3,v-3,u+3,v+3), fill="white")
        time = video_ticks[k]
        draw.text((12,355), f"{time:.2f} s" if time<=source_end else "Source ended · final pose held", font=font)
        contact = [foot for foot,load in zip(("left","right","other"),video_loads[k]) if load>0]
        draw.text((372,355), f"{time:.2f} s   Floor load on "+", ".join(contact), font=font)
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError("Video encoding failed")
