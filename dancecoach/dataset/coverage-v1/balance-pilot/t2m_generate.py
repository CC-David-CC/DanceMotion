"""Sample the released T2M-GPT pair from a pinned checkout on the GPU capture host."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import torch
from transformers import CLIPTextModelWithProjection, CLIPTokenizer

CODE = "b1446f1239f0fce579f922b5b10dd1b1103669cc"
WEIGHTS = "e311a992ac49d0123aafc019b24150ed763b83a0"
CLIP = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("checkout", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--count",type=int,default=48)
parser.add_argument("--start",type=int,default=261135000)
parser.add_argument("--arm-raises",action="store_true")
parser.add_argument("--phrases",type=Path,help="JSON list of prompt patterns using {side} and {free}")
args=parser.parse_args()
repo=args.checkout.resolve()
assert subprocess.check_output(["git","-C",repo,"rev-parse","HEAD"],text=True).strip()==CODE
sys.path.insert(0,str(repo))
# The upstream quaternion module uses NumPy's removed spelling for Python float.
if "float" not in vars(np):
    np.float=float
from models.t2m_trans import Text2Motion_Transformer
from models.vqvae import HumanVQVAE
from utils.motion_process import recover_from_ric

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

w=repo/"weights"
files=["VQVAE/net_last.pth","VQTransformer_corruption05/net_best_fid.pth","meta/mean.npy","meta/std.npy"]
expected = ("656c69d6741377e476d77cc213a9570578fab1b064b3c77ec3f4df15a1bad62a",
            "297716615cedec3bbbcd7697938fdcede99b1ca72fdf689d415d1e77af4cf9b7",
            "0bdb5ba69a3a9e34d71990db15bc535ebc024c8d95ddb5574196f96058faa7d3",
            "6a5f7d60301c9465972fc225f8ad0ee8f957e7720431189123eb6d15873a9557")
hashes={name:digest(w/name) for name in files}
if tuple(hashes.values())!=expected:
    raise ValueError("T2M-GPT files differ from the verified checkpoint bundle")
vault=SimpleNamespace(quantizer="ema_reset",mu=.99,dataname="t2m")
vq=HumanVQVAE(vault,512,512,512,2,2,512,3,3)
lm=Text2Motion_Transformer(512,1024,512,51,9,16,.1,4)
for model,file,key in zip([vq,lm],files,["net","trans"]):
    model.load_state_dict(torch.load(w/file,map_location="cpu",weights_only=True)[key],strict=True)
    model.cuda().eval()
clip_args=dict(revision=CLIP,local_files_only=True)
text=CLIPTextModelWithProjection.from_pretrained("openai/clip-vit-base-patch32",**clip_args).cuda().eval()
tokenizer=CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32",**clip_args)
mean,std=[torch.from_numpy(np.load(w/name)).cuda() for name in files[2:]]
out=args.output
out.mkdir(parents=True,exist_ok=True)
meta=dict(model="vumichien/T2M-GPT",revision=WEIGHTS,source_commit=CODE,clip_revision=CLIP,
          files=hashes,gpu=torch.cuda.get_device_name(),
          torch=str(torch.__version__),fps=20)
(out/"model.json").write_text(json.dumps(meta,indent=2)+"\n")
phrases=["A person stands on their {side} leg, lifting their {free} knee, pauses for two seconds and lowers it.",
         "A person is standing still. They slowly raise their {free} foot, balance on their {side} foot, and put the {free} foot down."]
if args.arm_raises:
    phrases=["A person stands still, raises their {side} hand above their head, and lowers it again.",
             "Standing with arms at their sides, a person slowly lifts just their {side} arm up and brings it back down."]
if args.phrases:
    phrases=json.loads(args.phrases.read_text())
seed=args.start
with torch.inference_mode():
    for pattern in phrases:
        for side,free in (("left","right"),("right","left")):
            prompt=pattern.format(side=side,free=free)
            tokens=tokenizer(prompt,return_tensors="pt").to("cuda")
            embedding=text(**tokens).text_embeds
            for _ in range(args.count):
                skill="raise-"+side if args.arm_raises else side+"-stance"
                folder=out/skill/str(seed)
                folder.mkdir(parents=True,exist_ok=True)
                torch.manual_seed(seed)
                idx=lm.sample(embedding,True)
                y=vq.forward_decoder(idx)*std+mean
                pose=recover_from_ric(y.float(),22)[0].cpu().numpy()
                assert np.isfinite(pose).all() and pose.shape==(4*idx.shape[1],22,3)
                np.savez_compressed(folder/"motion.npz",positions_y_up=pose,tokens=idx.cpu().numpy(),features=y.cpu().numpy())
                (folder/"generation.json").write_text(json.dumps(dict(**meta,prompt=prompt,seed=seed,frames=len(pose)),indent=2)+"\n")
                seed+=1
