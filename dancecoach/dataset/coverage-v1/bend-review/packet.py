"""Build a video-only reviewer packet and a separate, physics-derived evaluator key."""
import csv
import hashlib
import json
import shutil
from pathlib import Path
import subprocess
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
GROUPS = HERE.parent / "supplement-groups"
CASES = {"clip-1":"timing-lake", "clip-2":"timing-amber", "clip-3":"timing-fern"}
COLUMNS = ["clip", "reviewer", "first", "blue_start_s", "blue_end_s", "orange_start_s",
           "orange_end_s", "view_1", "view_2", "notes"]
TIE_SECONDS = 0.20


def build():
    out = HERE / "reviewer"
    out.mkdir(exist_ok=True)
    with (HERE/"blank-answers.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows({"clip":clip} for clip in CASES)
    key = {}
    with ZipFile(HERE/"review-packet.tmp","w") as bundle:
        bundle.write(HERE/"REVIEW.txt","REVIEW.txt")
        bundle.write(HERE/"blank-answers.csv","answers.csv")
        for clip,group in CASES.items():
            folder = GROUPS/group
            report = json.loads((folder/"bend-check.json").read_text())
            subjects = report["subjects"]
            assert [s["id"] for s in subjects] == ["dancer_001","dancer_002"]
            path = folder/"review.mp4"
            probe = json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames",
                "-show_entries","stream=nb_read_frames,avg_frame_rate,width,height,codec_name",
                "-of","json",path]))["streams"]
            assert len(probe)==1 and probe[0]["avg_frame_rate"]=="50/1" and probe[0]["codec_name"]=="h264"
            frames=int(probe[0]["nb_read_frames"])
            assert frames==json.loads((folder/"studio/scene.json").read_text())["frames"]
            blue,orange=[s["peak_scene_s"] for s in subjects]
            first = "together" if abs(blue-orange)<=TIE_SECONDS else ("blue" if blue<orange else "orange")
            key[clip]=dict(scene=group,media_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                           final_tick_s=(frames-1)/50,blue=blue,orange=orange,first=first)
            public_copy=out/(clip+".mp4")
            shutil.copyfile(path,public_copy)
            bundle.write(public_copy,public_copy.name)
    assert {v["first"] for v in key.values()}=={"together","orange","blue"}
    (HERE/"evaluation-key.json").write_text(json.dumps(key,indent=2)+"\n")
    (HERE/"review-packet.tmp").replace(HERE/"review-packet.zip")


if __name__=="__main__":
    build()
