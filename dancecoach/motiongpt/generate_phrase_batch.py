"""Generate a resumable sequence of written proposals on the MotionGPT GPU."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("bank",type=Path)
    p.add_argument("phrases",type=Path)
    p.add_argument("--start",type=int,required=True)
    p.add_argument("--count",type=int,default=12)
    a=p.parse_args()
    if a.count<2: p.error("batch count must be at least two")
    prompts=json.loads(a.phrases.read_text())
    source=Path(__file__).with_name("generate.py")
    script="generate-"+hashlib.sha256(source.read_bytes()).hexdigest()[:16]+".py"
    subprocess.run(["rsync","-a",source,"llm-60:dancecoach-motion/"+script],check=True)
    seed=a.start
    for i in range(max(map(len,prompts.values()))):
        for skill,variants in prompts.items():
            if i>=len(variants): continue
            prompt="Generate motion: "+variants[i]
            dest=a.bank/skill
            dest.mkdir(parents=True,exist_ok=True)
            name=f"phrases-{skill}-{seed}"
            files=[dest/str(s)/"generation.json" for s in range(seed,seed+a.count)]
            if not all(f.exists() for f in files):
                cmd=["../legacy/bin/python","../"+script,"../"+name,
                     "--count",str(a.count),"--seed",str(seed),"--prompt",prompt]
                # A complete remote batch can survive a disconnected rsync.
                final=f"../{name}/{seed+a.count-1}/generation.json"
                remote=f"cd dancecoach-motion/MotionGPT && (test -s {final} || HF_HUB_OFFLINE=1 {shlex.join(cmd)} > ../{name}.log 2>&1)"
                subprocess.run(["ssh","llm-60",remote],check=True)
                subprocess.run(["rsync","-a",f"llm-60:dancecoach-motion/{name}/",str(dest)+"/"],check=True)
            for f in files:
                meta=json.loads(f.read_text())
                if meta["prompt"]!=prompt or meta["seed"]!=int(f.parent.name):
                    raise ValueError(f"Seed or prompt mismatch in {f}")
            seed+=a.count


if __name__=="__main__":
    main()
