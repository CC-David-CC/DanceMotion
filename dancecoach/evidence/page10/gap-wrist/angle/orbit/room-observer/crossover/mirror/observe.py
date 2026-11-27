"""Run the deployed observer on saved RGB and losslessly reflected JPEGs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[5]))
from replay_pose_service import infer

parser=argparse.ArgumentParser()
parser.add_argument("--jpegtran",default="jpegtran")
args=parser.parse_args()
source=here.parent/"crop/inputs"
for take in sorted(source.iterdir()):
    for room in sorted(take.iterdir()):
        records={}
        for name in ("native","mirror"):
            inputs=[]
            for path in sorted(room.glob("*/*.jpg")):
                data=path.read_bytes()
                if name=="mirror":
                    data=subprocess.run([args.jpegtran,"-perfect","-flip","horizontal"],input=data,
                                        stdout=subprocess.PIPE,check=True).stdout
                    dest=here/"images"/path.relative_to(source)
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    dest.write_bytes(data)
                key=str(path.relative_to(room))
                records.setdefault(key,{})[name+"_sha256"]=hashlib.sha256(data).hexdigest()
                inputs.append((key,data))
            predictions=infer([data for _,data in inputs])
            for (key,_),pose in zip(inputs,predictions,strict=True):
                records[key][name]=pose
        (here/f"{take.name}-{room.name}.json").write_text(json.dumps(records,separators=(",",":"))+"\n")
