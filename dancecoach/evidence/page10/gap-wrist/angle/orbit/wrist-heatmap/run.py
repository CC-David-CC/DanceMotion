import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from model import ArmHeatmaps,decode

parser=argparse.ArgumentParser()
parser.add_argument('--inference-only',action='store_true')
parser.add_argument('--mirror-training',action='store_true',help='Reflect half each training batch and exchange left/right landmark channels.')
args=parser.parse_args()
here=Path(__file__).resolve().parent
seed=261125731
torch.manual_seed(seed)
device='cuda' if torch.cuda.is_available() else 'cpu'
torch.set_float32_matmul_precision('high')
model=ArmHeatmaps().to(device,memory_format=torch.channels_last)
weights=here/'arm-heatmaps.pt'
if not args.inference_only:
    with np.load(here/'training.npz') as d:
        x=torch.tensor(d['x'],device=device)[:,None].float()/255
        xy=torch.tensor(d['xy'],device=device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
    steps=600
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.0001)
    axis=torch.arange(80,device=device)
    for step in range(steps):
        idx=torch.randint(len(x),(32,),device=device)
        images=x[idx]
        points=xy[idx]
        if args.mirror_training:
            half=len(images)//2
            images[:half]=images[:half].flip(-1)
            reflected=points[:half,[1,0,3,2,5,4]].clone()
            reflected[:,:,0]=319-reflected[:,:,0]
            points[:half]=reflected
        shift=torch.randint(-16,17,(2,),device=device).tolist()
        # Pad using the stage's border value so a translation does not wrap a limb.
        images=F.pad(images,(16,16,16,16),mode='replicate')[:,:,16-shift[1]:176-shift[1],16-shift[0]:176-shift[0]]
        scale=torch.rand(32,1,1,1,device=device)*.6+.7
        images=(images*scale+torch.rand_like(scale)*.18-.09).clamp(0,1)
        centers=(points+xy.new_tensor(shift)*2-1.5)/4
        dsq=(axis-centers[:,:,0,None]).square()[:,:,None,:]+(axis-centers[:,:,1,None]).square()[:,:,:,None]
        target=(-dsq/(2*1.4**2)).exp()
        target=target/target.sum((2,3),keepdim=True).clamp_min(1e-12)
        logits=model(images.contiguous(memory_format=torch.channels_last))
        loss=-(target.flatten(2)*logits.flatten(2).log_softmax(-1)).sum(-1).mean()
        optimizer.zero_grad();loss.backward();optimizer.step();schedule.step()
        if step%100==0:print(step,loss.item(),flush=True)
    torch.save(model.state_dict(),weights)
    (here/'run.json').write_text(json.dumps(dict(seed=seed,mirror_training=args.mirror_training,steps=steps,batch=32,examples=len(x),device=torch.cuda.get_device_name() if device=='cuda' else 'cpu',
        torch=torch.__version__,weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
        training_sha256=hashlib.sha256((here/'training.npz').read_bytes()).hexdigest()),indent=2)+'\n')
model.load_state_dict(torch.load(weights,map_location=device,weights_only=True));model.eval()
with torch.inference_mode():
    for path in sorted(here.glob('input-*.npz')):
        with np.load(path) as d: x=d['x']
        batch=x.reshape(-1,160,160)
        results=[]
        for i in range(0,len(batch),32):
            im=torch.from_numpy(batch[i:i+32]).to(device)[:,None].float()/255
            results.append(decode(model(im.contiguous(memory_format=torch.channels_last))).cpu().numpy())
        np.savez_compressed(here/path.name.replace('input-','pred-'),xy=np.concatenate(results).reshape(*x.shape[:2],6,2))
