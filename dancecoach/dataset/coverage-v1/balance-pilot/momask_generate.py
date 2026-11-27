"""Generate raw HumanML balance proposals from the authors' MoMask release.

Run from the pinned MoMask checkout with the output directory as argument.
Each seed identifies one batch. The batch index identifies its conditioning text.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
# Upstream quaternion.py uses NumPy's historical name for Python float.
np.float = float
from gen_t2m import get_opt, load_vq_model, load_res_model, load_trans_model, recover_from_ric
from utils.fixseed import fixseed


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main(out):
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    if commit != '94a6636c9c463b7a9414c3401a6f1b67e6c51824':
        raise ValueError('Unexpected MoMask checkout')
    device = torch.device('cuda:0')
    root = Path('checkpoints/t2m')
    def options(name):
        return get_opt(str(root/name/'opt.txt'), device)
    opt = options('t2m_nlayer8_nhead6_ld384_ff1024_cdp0.1_rvq6ns')
    vopt = options(opt.vq_name)
    vopt.dim_pose = 263
    decoder, _ = load_vq_model(vopt)
    opt.num_tokens = vopt.nb_code
    opt.num_quantizers = vopt.num_quantizers
    opt.code_dim = vopt.code_dim
    ropt = options('tres_nlayer8_ld384_ff1024_rvq6ns_cdp0.2_sw')
    assert ropt.vq_name == opt.vq_name
    residual = load_res_model(ropt, vopt, opt).to(device).eval()
    masked = load_trans_model(opt, opt, 'latest.tar').to(device).eval()
    decoder.to(device).eval()
    mean, std = [np.load(root/opt.vq_name/'meta'/f'{name}.npy') for name in ('mean', 'std')]
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in root.rglob('*') if p.is_file())
    metadata = dict(model='MoMask', code_commit=commit, weights_archive_sha256=sha(Path('humanml3d_models.zip')),
                    files={str(p):sha(p) for p in files}, clip='OpenAI ViT-B/32',
                    clip_sha256=sha(Path.home()/'.cache/clip/ViT-B-32.pt'),
                    torch=str(torch.__version__), gpu=torch.cuda.get_device_name(), fps=20,
                    frames=160, mask_steps=18, mask_guidance=4, residual_guidance=5)
    (out/'model.json').write_text(json.dumps(metadata, indent=2)+'\n')
    batch = []
    for stance, free in [('left','right'), ('right','left')]:
        for pattern in [
            'A person stands still, slowly lifts the {free} knee and balances on the {stance} foot for two seconds, then puts the {free} foot back down.',
            'Standing on both feet, a person shifts weight onto their {stance} leg, lifts their {free} foot, holds still for three seconds, then lowers it.'
        ]:
            batch.append((stance, pattern.format(stance=stance, free=free)))
    prompts = [p for _,p in batch]
    lengths = torch.full((len(batch),), 40, device=device)
    with torch.inference_mode():
        for seed in range(261140000, 261140012):
            fixseed(seed)
            coarse = masked.generate(prompts, lengths, timesteps=18, cond_scale=4, temperature=1,
                                     topk_filter_thres=.9, gsample=False)
            codes = residual.generate(coarse, prompts, lengths, temperature=1, cond_scale=5)
            features = decoder.forward_decoder(codes).cpu().numpy()*std+mean
            points = recover_from_ric(torch.from_numpy(features).float(),22).numpy()
            if points.shape != (len(batch),160,22,3) or not np.isfinite(points).all():
                raise ValueError('Invalid raw joint trajectory')
            for index,(stance,prompt) in enumerate(batch):
                folder = out/f'{stance}-stance'/f'{seed}-{index}'
                folder.mkdir(exist_ok=True,parents=True)
                np.savez_compressed(folder/'motion.npz', features=features[index], positions_y_up=points[index],
                                    codes=codes[index].cpu().numpy())
                generation = dict(model='MoMask',seed=seed,batch_index=index,prompt=prompt,fps=20,frames=160)
                (folder/'generation.json').write_text(json.dumps(generation,indent=2)+'\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
