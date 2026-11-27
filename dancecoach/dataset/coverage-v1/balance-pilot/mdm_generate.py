"""Run from the official MDM checkout beside the project's staged HumanML statistics."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
np.float = float  # Upstream HumanML quaternion routines use the historical alias.
# This entry point decodes the native HumanML vector directly to joints. The
# optional SMPL surface converter is never called in this representation.
mesh = ModuleType("model.rotation2xyz")
mesh.Rotation2xyz = lambda **kwargs: SimpleNamespace(smpl_model=torch.nn.Identity())
sys.modules[mesh.__name__] = mesh
from data_loaders.humanml.scripts.motion_process import recover_from_ric
from model.cfg_sampler import ClassifierFreeSampleModel
from utils.model_util import create_model_and_diffusion, load_model_wo_clip


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@torch.inference_mode()
def generate(output):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    weights = Path("save/humanml_enc_512_50steps/model000750000.pt")
    weights_hash = digest(weights)
    if commit != "ef8edce6a53c6ab19e53b4d4dcf15bc0bc60a778" or weights_hash != "0fbdc8547c8f262b8838645586790b55f983d90db3bb7ed58e4b5d49429587ca":
        raise ValueError("Unexpected MDM source revision or weights")
    config = weights.with_name("args.json")
    args = SimpleNamespace(**json.loads(config.read_text()))
    net, diffusion = create_model_and_diffusion(args, SimpleNamespace(dataset=SimpleNamespace()))
    state = torch.load(weights, map_location="cpu", weights_only=True)
    load_model_wo_clip(net, state.get("model", state))
    net.cuda()
    net.eval()
    model = ClassifierFreeSampleModel(net)
    stats = Path("../omnicontrol/dataset/HumanML3D")
    paths = [stats / name for name in ("Mean.npy", "Std.npy")]
    mean, std = (torch.from_numpy(np.load(path)).cuda() for path in paths)
    prompts = [f"Stand on your {stance} leg, lift your {free} foot, hold it still and lower it."
               for stance, free in [("left", "right"), ("right", "left")]] * 12
    count, frames = len(prompts), 196
    info = dict(model="MDM HumanML3D encoder 50-step", source_commit=commit, checkpoint_sha256=weights_hash,
                config_sha256=digest(config), stats={p.name: digest(p) for p in paths},
                clip_sha256=digest(Path.home()/".cache/clip/ViT-B-32.pt"), fps=20, frames=frames,
                steps=diffusion.num_timesteps, cfg=2.5, batch_size=count, gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__))
    for seed in (261140000, 261140001):
        torch.manual_seed(seed)
        conditions = dict(text=prompts, lengths=torch.full((count,), frames, device="cuda"),
                          mask=torch.ones(count, 1, 1, frames, dtype=torch.bool, device="cuda"),
                          scale=torch.full((count,), 2.5, device="cuda"))
        samples = diffusion.p_sample_loop(model, (count, 263, 1, frames), clip_denoised=False,
                                          model_kwargs={"y": conditions})
        features = samples[:, :, 0].transpose(1, 2) * std + mean
        joints = recover_from_ric(features, 22).cpu().numpy()
        if joints.shape != (count, frames, 22, 3) or not np.isfinite(joints).all():
            raise ValueError("Invalid HumanML motion")
        for index, prompt in enumerate(prompts):
            stance = ("left", "right")[index % 2]
            folder = output / f"{stance}-stance" / f"{seed}-{index}"
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder/"motion.npz", features=features[index].cpu().numpy(),
                                positions_y_up=joints[index])
            record = dict(info, seed=seed, batch_index=index, prompt=prompt)
            (folder/"generation.json").write_text(json.dumps(record, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    generate(parser.parse_args().output)
