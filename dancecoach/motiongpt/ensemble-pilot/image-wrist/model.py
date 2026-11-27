"""RGB wrist heatmap model. Run with train, or predict INPUT.npz OUTPUT.npy."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

class Wrists(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(3,24,5,stride=2,padding=2),nn.BatchNorm2d(24),nn.ReLU(),
            nn.Conv2d(24,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU())
        self.context=nn.Sequential(nn.MaxPool2d(2),nn.Conv2d(32,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU(),
            nn.MaxPool2d(2),nn.Conv2d(64,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU(),
            nn.Conv2d(64,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU())
        self.head=nn.Sequential(nn.Conv2d(96,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.Conv2d(32,2,1))
    def forward(self,x):
        x=self.encoder(x)
        coarse=F.interpolate(self.context(x),size=x.shape[2:],mode='bilinear',align_corners=False)
        return self.head(torch.cat([x,coarse],1))

def pixels(array):
    return torch.from_numpy(array).to(device).permute(0,3,1,2).float()/255.

if __name__=='__main__':
    torch.manual_seed(731)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model=Wrists().to(device)
    if sys.argv[1]=='train':
        data=np.load('train.npz')
        x=pixels(data['rgb'])
        target=torch.from_numpy(data['uv']).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=.001)
        for step in range(1200):
            idx=torch.randint(len(x),(48,),device=device)
            batch=x[idx].clone()
            uv=target[idx].clone()
            flip=torch.rand(len(idx),device=device)<.5
            batch[flip]=batch[flip].flip([-1])
            uv[flip]=uv[flip].flip([1])
            uv[flip,:,0]=1-uv[flip,:,0]
            ok=((uv>=0)&(uv<1)).all(-1)
            bins=(32*uv).long().clamp(0,31)
            label=bins[:,:,1]*32+bins[:,:,0]
            logits=model(batch).flatten(2)
            loss=F.cross_entropy(logits[ok],label[ok])
            opt.zero_grad();loss.backward();opt.step()
        torch.save(model.cpu().state_dict(),'weights.pt')
        print('updates',step+1,'last batch loss',loss.item(),'peak CUDA MiB',torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else 0)
    elif sys.argv[1]=='predict':
        model.load_state_dict(torch.load('weights.pt',map_location=device,weights_only=True))
        model.eval()
        x=pixels(np.load(sys.argv[2])['rgb'])
        with torch.inference_mode():
            idx=torch.cat([model(chunk).flatten(2).argmax(-1) for chunk in x.split(64)])
        np.save(sys.argv[3],(torch.stack([idx%32,idx//32],-1).cpu().numpy()+.5)/32)
    else:raise ValueError('Expected train or predict')
