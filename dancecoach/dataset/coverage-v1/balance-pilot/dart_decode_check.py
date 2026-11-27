"""Replay every saved final DART latent through the pinned VAE and verify native features."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import pickle
import numpy as np
import torch

from dart_weight_check import AutoMldVae,load_weights


@torch.inference_mode()
def check(bank):
    manifest=json.loads((bank/'manifest.json').read_text())
    weights=Path('mvae/mvae_fps_clip/checkpoint_200000.pt')
    stats=Path('data/seq_data_zero_male/mean_std_h2_f8.pkl')
    assert sha256(weights.read_bytes()).hexdigest()==manifest['vae_sha256']
    assert sha256(stats.read_bytes()).hexdigest()==manifest['normalization_sha256']
    vae=load_weights(AutoMldVae(nfeats=276,h_dim=256,ff_size=1024,num_heads=4,num_layers=7,latent_dim=(1,256)),weights)
    with stats.open('rb') as f:
        mean,std=[a.cuda() for a in pickle.load(f)]
    results=[]
    for path in sorted(bank.glob('*/*/motion.npz')):
        with np.load(path) as f:
            z=torch.from_numpy(f['final_latent']).cuda().transpose(0,1)
            history=torch.from_numpy(f['input_history']).cuda()
            decoded=(vae.decode(z,history,8,scale_latent=True)*std+mean).cpu().numpy()
            delta=decoded-f['native_features']
            error=np.linalg.norm(delta[...,144:210].reshape(38,8,22,3),axis=-1).max()
            assert error<.0001 and np.max(abs(delta))<.0001
        results.append(dict(clip=str(path.parent.relative_to(bank)),peak_joint_m=float(error),
                            peak_feature_difference=float(np.max(abs(delta)))))
    assert len(results)==len(manifest['actions'])*manifest['samples_per_prompt']
    (bank/'decoder-replay.json').write_text(json.dumps(dict(blocks=38*len(results),rows=results),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bank',type=Path)
    check(p.parse_args().bank)
