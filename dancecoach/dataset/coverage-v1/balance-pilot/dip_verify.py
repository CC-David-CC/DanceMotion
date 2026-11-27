"""Re-run each frozen final denoising call and decode the archived clips independently."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dip_generate import load_planner, recover_from_ric, sha


@torch.no_grad()
def verify(bank):
    _, weights, _, args, model, _, mean, std = load_planner(False)
    weights_hash = sha(weights)
    with np.load(bank/'prefix.npz') as z:
        features = torch.from_numpy(z['features']).cuda()
    rows = []
    request_path=bank/'request.json'
    request=json.loads(request_path.read_text()) if request_path.exists() else None
    seeds=(request['seed'],) if request else (261140000, 261140001)
    for seed in seeds:
        records = sorted(bank.glob(f'*/*{seed}-*/generation.json'),
                         key=lambda p: json.loads(p.read_text())['batch_index'])
        metadata = [json.loads(p.read_text()) for p in records]
        assert [m['batch_index'] for m in metadata] == list(range(request['samples'] if request else 24))
        assert all(m['seed']==seed and m['checkpoint_sha256']==weights_hash for m in metadata)
        if request:
            from balance_prompt import stance_from_text
            side=stance_from_text(request['prompt'])
            for m in metadata:
                assert m['prompt']==request['prompt'] and m['block_prompts']==[request['prompt']]*5
                assert m['requested_side']==m['guide_side']==side
        native, latents, raw = [], [], []
        for p in records:
            with np.load(p.with_name('motion.npz')) as z:
                native.append(z['features'])
                latents.append(z['final_step_latents'])
                raw.append(z['positions_y_up'])
        native = torch.from_numpy(np.stack(native)).cuda()
        z = torch.from_numpy(np.stack(latents)).cuda()
        count = len(records)
        prefix = ((features-mean)/std).transpose(1,2).unsqueeze(2).repeat(count,1,1,1)
        blocks = []
        for i in range(5):
            prompts = [m['block_prompts'][i] for m in metadata]
            conditions = dict(prefix=prefix, text=prompts, text_embed=model.encode_text(prompts),
                              scale=torch.full((count,), 5., device='cuda'),
                              mask=torch.ones(count,1,1,args.pred_len,dtype=torch.bool,device='cuda'))
            result = model(z[:,i,1].contiguous(),torch.zeros(count,dtype=torch.long,device='cuda'),y=conditions)
            blocks.append(result[:, :, 0].transpose(1,2)*std+mean)
            prefix = result[..., -args.context_len:]
        repeated = torch.cat(blocks,dim=1)
        xyz = recover_from_ric(torch.cat([features.repeat(count,1,1),repeated],dim=1),22)[:,args.context_len:]
        difference = (repeated-native).abs().amax(dim=(1,2)).cpu().numpy()
        error = np.linalg.norm(xyz.cpu().numpy()-np.stack(raw),axis=-1).max(axis=(1,2))
        if difference.max()>1e-4 or error.max()>1e-4:
            raise ValueError(f'Replay disagrees: {difference.max()}, {error.max()}')
        for i, p in enumerate(records):
            rows.append(dict(clip=str(p.parent.relative_to(bank)), sha256=sha(p.with_name('motion.npz')),
                             peak_feature_difference=float(difference[i]),peak_joint_difference_m=float(error[i])))
    (bank/'model-replay.json').write_text(json.dumps(dict(checkpoint_sha256=weights_hash,blocks=5*len(rows),
          max_joint_difference_m=max(r['peak_joint_difference_m'] for r in rows),rows=rows),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bank',type=Path)
    verify(parser.parse_args().bank)
