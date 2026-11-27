"""Match both reviewer video panels to verified capture frames and exercise timing scores."""
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image

from packet import CASES, COLUMNS, GROUPS, HERE
from score import score


def verify():
    key=json.loads((HERE/"evaluation-key.json").read_text())
    audit={}
    with ZipFile(HERE/"review-packet.zip") as z, TemporaryDirectory() as tmp:
        assert sorted(z.namelist())==sorted(["REVIEW.txt","answers.csv",*(k+".mp4" for k in key)])
        template=list(csv.DictReader(io.StringIO(z.read("answers.csv").decode())))
        assert [r["clip"] for r in template]==list(key)
        assert all(all(not v for k,v in row.items() if k!="clip") for row in template)
        for clip,name in CASES.items():
            path=Path(tmp)/"clip.mp4"
            path.write_bytes(z.read(clip+".mp4"))
            assert hashlib.sha256(path.read_bytes()).hexdigest()==key[clip]["media_sha256"]
            with np.load(GROUPS/name/"training.npz") as data:
                cameras=data["cameras"].tolist()
                indices=[cameras.index(c) for c in ("WallLow","MobileB")]
                studio=data["rooms"].tolist().index("studio")
                expected=data["rgb"][studio][:,indices]
            # Decode the exact file in the handoff and compare each view to the
            # corresponding native-image derivative, allowing H.264 rounding.
            frame_bytes=768*288*3
            cmd=["ffmpeg","-v","error","-i",str(path),"-vf","crop=768:288:0:28",
                 "-f","rawvideo","-pix_fmt","rgb24","pipe:1"]
            worst=0.
            with subprocess.Popen(cmd,stdout=subprocess.PIPE) as proc:
                for refs in expected:
                    raw=np.frombuffer(proc.stdout.read(frame_bytes),dtype=np.uint8).reshape(288,768,3)
                    for half,ref in zip(np.hsplit(raw,2),refs,strict=True):
                        small=Image.fromarray(half).resize((64,48),Image.Resampling.BOX)
                        mae=np.abs(np.asarray(small,dtype=float)-ref).mean()
                        worst=max(worst,mae)
                        assert mae<4.0,(clip,mae)
                assert proc.stdout.read(1)==b"" and proc.wait()==0
            audit[clip]=dict(verified_frames=len(expected),views_per_frame=2,
                             maximum_frame_view_mean_absolute_rgb_error_8bit=worst)
        # Machine-generated fixtures only, never written into a reviewer packet.
        for i,row in enumerate(template):
            truth=key[row["clip"]]
            row.update(reviewer="mechanical test",first=truth["first"],view_1="both",view_2="neither")
            for who in ("blue","orange"):
                row[who+"_start_s"]=row[who+"_end_s"]=round(truth[who],2)
            if i==1:
                row["first"]="orange" if truth["first"]=="blue" else "blue"
            if i==2:
                row.update(first="unclear",blue_start_s="",blue_end_s="")
        answer=Path(tmp)/"test.csv"
        with answer.open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(template)
        results=score(answer,key)["cases"]
        assert [r["order_correct"] for r in results]==[True,False,None]
        assert results[0]["blue"]["contains_peak"] and results[2]["blue"] is None
    (HERE/"verification.json").write_text(json.dumps(dict(media=audit,
        scoring_checks=["order_match","order_mismatch","abstention","timing_interval","missing_interval"],
        packet_sha256=hashlib.sha256((HERE/"review-packet.zip").read_bytes()).hexdigest()),indent=2)+"\n")


if __name__=="__main__":
    verify()
