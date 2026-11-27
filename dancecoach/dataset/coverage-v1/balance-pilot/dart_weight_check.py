"""Check DART's BABEL denoiser and paired VAE on two written cues with identical inputs."""
import json
from pathlib import Path

import clip
import numpy as np
import torch
from model.mld_denoiser import DenoiserTransformer
from model.mld_vae import AutoMldVae


def load_weights(model, path):
    state = torch.load(path, map_location='cpu', weights_only=True)['model_state_dict']
    model.load_state_dict(state, strict=True)
    if isinstance(model, AutoMldVae):
        # Upstream initializes integer buffers and restores the float scales after loading.
        model.latent_mean = state['latent_mean']
        model.latent_std = state['latent_std']
    return model.eval().cuda()


def models():
    denoiser = load_weights(DenoiserTransformer(
        h_dim=512, ff_size=1024, num_heads=4, num_layers=8, history_shape=(2, 276),
        noise_shape=(1, 256), cond_mask_prob=.1, activation='gelu'),
        'mld_denoiser/mld_fps_clip_repeat_euler/checkpoint_300000.pt')
    vae = load_weights(AutoMldVae(nfeats=276, h_dim=256, ff_size=1024,
                                   num_heads=4, num_layers=7, latent_dim=(1, 256)),
                       'mvae/mvae_fps_clip/checkpoint_200000.pt')
    return denoiser, vae


@torch.inference_mode()
def main():
    torch.manual_seed(261140053)
    prompts = ['Stand on your left leg.', 'Wave your right hand twice.']
    denoiser, vae = models()
    encoder, _ = clip.load('ViT-B/32', device='cuda')
    history = torch.zeros(2, 2, 276, device='cuda')
    noise = torch.randn(1, 1, 256, device='cuda').repeat(2, 1, 1)
    text = encoder.encode_text(clip.tokenize(prompts).cuda()).float()
    latent = denoiser(noise, torch.zeros(2, device='cuda', dtype=torch.long),
                      y=dict(text_embedding=text, history_motion_normalized=history))
    decoded = vae.decode(latent.transpose(0, 1), history, 8, scale_latent=True)
    assert decoded.shape == (2, 8, 276) and torch.isfinite(decoded).all()
    delta = (decoded[0] - decoded[1]).abs().max().item()
    assert delta > 0
    np.savez_compressed('dart-weight-check.npz', decoded=decoded.cpu().numpy(), noise=noise.cpu().numpy())
    report = dict(prompts=prompts, seed=261140053, shape=list(decoded.shape), peak_feature_difference=delta,
                  gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  method='One denoiser call at timestep zero and a VAE decode with zero normalized history. Feature-space smoke test only.')
    Path('dart-weight-check.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
