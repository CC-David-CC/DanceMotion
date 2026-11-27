"""Encode the full paired RGB sequence and the camera-supported excerpt with simulation times."""
from pathlib import Path
import argparse
import json
import subprocess
from PIL import Image,ImageDraw,ImageFont

bank=Path(__file__).resolve().parent
out=bank.parents[2]/"site/6/confirmed-raise"
pair=next(p for p in json.loads((bank/"repetition-evidence.json").read_text()) if
          p["views"][0][:2]==["proportion-transfer-bank/camera-test","orbit"])
arm=next(a for a in pair["arms"] if a["side"]==0)
interval,=arm["intervals"]
start,end=[interval[i]["time_s"] for i in (0,-1)]
parser=argparse.ArgumentParser()
parser.add_argument("--corrected-feet",action="store_true")
args=parser.parse_args()
check=json.loads((bank/"corrected-feet/observer-check.json").read_text())
verified,=next(r for r in check["rows"] if r["side"]==0)["intervals"]
assert verified["verified"]
if args.corrected_feet:
    start,end=verified["start_s"],verified["end_s"]
streams=[]
for directory,view,_ in pair["views"]:
    capture=bank.parent/directory/arm["clip"]/"capture"
    if args.corrected_feet:
        capture=bank/"corrected-feet/capture"
        view=("front","orbit")[len(streams)]
    shots=json.loads((capture/"scene.json").read_text())["shots"]
    streams.append([(s["time_s"],capture/view/f"{s['tick']:04d}.png") for s in shots if s["view"]==view])
font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",20)
for name in ("whole","interval"):
    command=["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","960x394","-r","10","-i","-",
             "-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",str(out/(("fitted-" if args.corrected_feet else "")+name+".mp4"))]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as proc:
        for (time,a),(other,b) in zip(*streams,strict=True):
            assert time==other
            if name=="interval" and not start<=time<=end:continue
            panel=Image.new("RGB",(960,394),"#15202a")
            for i,path in enumerate((a,b)):
                with Image.open(path) as image:panel.paste(image.convert("RGB").resize((480,360)),(i*480,34))
            draw=ImageDraw.Draw(panel)
            draw.text((10,4),f"Camera 1     {time:.2f} s",font=font)
            draw.text((490,4),f"Camera 2     {time:.2f} s",font=font)
            proc.stdin.write(panel.tobytes())
        proc.stdin.close()
        assert proc.wait()==0

# Cite the verified appearance shown by default in the public player.
event=dict(id="third-rig-confirmed-left-raise",session="Third-rig left raise confirmed by two oblique cameras",
           label="Left wrist above shoulder in both oblique views of the third rig",
           subject="dancer_001",video="confirmed-raise/",start_s=verified["start_s"],end_s=verified["end_s"],
           observer_method="Frozen ViTPose image landmarks from both synchronized views",
           camera_sample_count=verified["camera_samples"],camera_sample_rate_hz=10,
           verification_method="MuJoCo realized wrist height compared with same-side shoulder at 50 Hz",
           verified_simulation_samples=verified["physics_samples"],source_seed=261126202,appearance="ankle-fitted render",
           scope="One synthetic raise. Camera agreement establishes a supported interval; peak height is unmeasured by this event.")
catalog=out.parent/"events.json"
record=json.loads(catalog.read_text())
record["events"]=[e for e in record["events"] if e["id"]!=event["id"]]+[event]
catalog.write_text(json.dumps(record,indent=2,ensure_ascii=False)+"\n")
