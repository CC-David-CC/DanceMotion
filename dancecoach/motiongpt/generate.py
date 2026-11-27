"""Run from the pinned OpenMotionLab/MotionGPT checkout with its assets/meta."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, T5Config, T5ForConditionalGeneration
sys.path.insert(0,str(Path.cwd()))
from mGPT.archs.mgpt_vq import VQVae
# Load the upstream quaternion routines without its training dataset dependencies.
import importlib.util
spec=importlib.util.spec_from_file_location('quat',Path('mGPT/data/humanml/common/quaternion.py'))
quat=importlib.util.module_from_spec(spec)
spec.loader.exec_module(quat)
def recover_from_ric(data,count):
    angles=torch.zeros_like(data[...,0])
    angles[...,1:]=data[...,:-1,0]
    angles=angles.cumsum(-1)
    inverse=torch.zeros((*angles.shape,4))
    inverse[...,0]=angles.cos()
    inverse[...,2]=-angles.sin()
    delta=torch.zeros((*angles.shape,3))
    delta[...,1:,[0,2]]=data[...,:-1,1:3]
    root=quat.qrot(inverse,delta).cumsum(-2)
    root[...,1]=data[...,3]
    local=data[...,4:4+3*(count-1)].reshape(*angles.shape,count-1,3)
    world=quat.qrot(inverse.unsqueeze(-2).expand(*local.shape[:-1],4),local)
    world[...,0]+=root[...,0:1]
    world[...,2]+=root[...,2:3]
    return torch.cat((root.unsqueeze(-2),world),dim=-2)

parser = argparse.ArgumentParser()
parser.add_argument('output', type=Path)
parser.add_argument('--seed', type=int, default=261124101)
parser.add_argument('--prompt', default='Generate motion: a person raises both arms, lowers them, and steps sideways.')
parser.add_argument('--count', type=int, default=1, help="Generate consecutive seeds in separate child folders with one model load")
args = parser.parse_args()
if args.count < 1: parser.error("count must be positive")
seed = args.seed
prompt = args.prompt
torch.manual_seed(seed)
revision='a0a37a388137f15df8299c643a885a42b07772fe'
file=hf_hub_download('OpenMotionLab/MotionGPT-base','motiongpt_s3_h3d.tar',revision=revision,token=False)
state=torch.load(file,map_location='cpu',weights_only=False)['state_dict']
def weights(prefix):
    return {k.removeprefix(prefix):v for k,v in state.items() if k.startswith(prefix)}
lm_weights=weights('lm.language_model.')
config=T5Config.from_pretrained('google/flan-t5-base')
config.vocab_size=lm_weights['shared.weight'].shape[0]
tokenizer=AutoTokenizer.from_pretrained('google/flan-t5-base',legacy=True)
tokenizer.add_tokens([f'<motion_id_{i}>' for i in range(515)])
assert len(tokenizer)==config.vocab_size
model=T5ForConditionalGeneration(config)
model.load_state_dict(lm_weights)
model.cuda().eval()
vq=VQVae(nfeats=263,down_t=2)
vq.load_state_dict(weights('vae.'))
vq.cuda().eval()
with open(file,'rb') as stream:
    digest=hashlib.file_digest(stream,'sha256').hexdigest()
if args.count > 1:
    args.output.mkdir(exist_ok=False)
for seed in range(args.seed,args.seed+args.count):
    out = args.output if args.count == 1 else args.output/str(seed)
    if args.count > 1:
        torch.manual_seed(seed)
    with torch.inference_mode():
        inputs=tokenizer(prompt,padding='max_length',max_length=256,truncation=True,return_tensors='pt').to('cuda')
        generated=model.generate(**inputs,max_length=196,do_sample=True)
        text=tokenizer.decode(generated[0],skip_special_tokens=True)
        tokens=[int(s) for s in re.findall(r'<motion_id_(\d+)>',text) if int(s)<512]
        assert len(tokens)>1,text
        features=vq.decode(torch.tensor(tokens,device='cuda')).cpu()
        mean=np.load('assets/meta/mean.npy');std=np.load('assets/meta/std.npy')
        native=features*torch.from_numpy(std)+torch.from_numpy(mean)
        xyz=recover_from_ric(native.float(),22)[0].numpy()
    assert xyz.shape==(4*len(tokens),22,3) and np.isfinite(xyz).all()
    out.mkdir(exist_ok=False)
    np.savez(out/'motion.npz',positions_y_up=xyz,features=native.numpy(),tokens=tokens)
    (out/'generation.json').write_text(json.dumps(dict(prompt=prompt,seed=seed,revision=revision,checkpoint_sha256=digest,frames=len(xyz),fps=20,generated_text=text,source_commit='001aaca8d0ee218fc17f8265d11ac124044fe42f'),indent=2))
