"""Replay both saved synthetic views through the deployed single-frame pose service."""
import argparse
import base64
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from replay_pose_service import infer

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--archive", choices=["corrected-phone-rehearsal","identity-revision-rehearsal"], default="corrected-phone-rehearsal")
parser.add_argument("--phrase",choices=["original","retry"],default="retry")
args = parser.parse_args()
archive = here / args.archive
review = json.loads((archive / "dancecoach-answer-review.json").read_text())
timing = json.loads((archive / "dancecoach-room-timing.json").read_text())
event = next(e for e in review["intervals"] if e["id"] == args.phrase)
media = review["replay_media"]
keys = sorted({item["image"] for frame in media["intervals"][args.phrase]["frames"]
               for item in (frame,frame["companion"])})
images = [base64.b64decode(media["images"][key].split(",")[1]) for key in keys]
poses = dict(zip(keys,infer(images),strict=True))


def classify(key):
    pose = poses[key]
    for field in ("model_sha256","code_sha256"):
        assert pose["producer"][field] == timing["pose_producers"][0][field]
    n = pose["detected_up_to_two"]
    if n != 1:
        return "multiple candidates" if n == 2 else "no pose"
    points = pose["points"]
    names = ["right_shoulder","right_elbow","right_wrist"]
    missing = [name for name in names if name not in points]
    if missing:
        return "missing " + ", ".join(missing)
    w,h = pose["size"]
    pixels = [(points[name][0]*w,points[name][1]*h) for name in names]
    return "measurable" if min(math.dist(a,b) for a,b in zip(pixels,pixels[1:])) >= 2 else "short segment"


rows=[]
for frame in media["intervals"][args.phrase]["frames"]:
    companion=frame["companion"]
    rows.append(dict(primary_frame=frame["frame"],primary=classify(frame["image"]),
                     companion_frame=companion["frame"],companion=classify(companion["image"])))
counts=dict(Counter(row["primary"] for row in rows))
complementary=sum(row["primary"]!="measurable" and row["companion"]=="measurable" for row in rows)
assert counts.get("measurable",0)==event["measurable"] and counts.get("multiple candidates",0)==event["multiple_pose_samples"]
assert complementary==event["companion_view"]["complementary_pairs"]
report=dict(method="Rerun exact exported JPEGs through the deployed full-frame model with matching code and weights. Two virtual cameras show one simulated dancer.",
            source_sha256=hashlib.sha256((archive/"dancecoach-answer-review.json").read_bytes()).hexdigest(),
            summary=counts,complementary=complementary,rows=rows)
(archive/f"{args.phrase}-landmarks.json").write_text(json.dumps(report,indent=2)+"\n")
(archive/f"{args.phrase}-pose-responses.json").write_text(json.dumps(poses,separators=(",",":"))+"\n")
print(counts,complementary)
