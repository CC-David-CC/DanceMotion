"""Run from the pinned OmniControl checkout with HumanML3D stats and a standing pose."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import torch
from transformers import CLIPTextModelWithProjection, CLIPTokenizer

CODE = "76336a6e78f074f3ba7059643414b91a1eced9f2"
CLIP = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
CHECKPOINT = Path("save/omnicontrol_ckpt/model_humanml3d.pt")
HASH = "886b722e95496f4ceafd704c4e1d0578888733d12ce67429677b80a91a9c36d0"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def hints(anchor, side, trunk_support, transfer_advance):
    # Smoothly transfer the pelvis over the stance foot before lifting the free foot.
    t = np.arange(196) / 20
    def ramp(start, end):
        x = np.clip((t - start) / (end - start), 0, 1)
        return x*x*(3-2*x)
    transfer = ramp(.8-transfer_advance, 2.2-transfer_advance) - ramp(7.3, 8.8)
    rise = ramp(2.4, 3.8) - ramp(5.9, 7.2)
    target = np.broadcast_to(anchor, (196, 22, 3)).copy()
    target[:, 0, 0] += transfer * anchor[7+side, 0] * .95
    target[:, 0, 2] += transfer * anchor[7+side, 2] * .45
    if trunk_support:
        # Shift the large proximal masses toward the intended shoe before lift.
        # The previous fitted plans left their mass center 9 cm medial to the sole center.
        # These guide positions are proposals; actual support is evaluated after generation.
        outward = 1 if side == 0 else -1
        target[:,0,0] += outward*.065*transfer
        target[:,0,1] -= .025*transfer
        target[:,9,0] += (anchor[7+side,0]+outward*.09)*transfer
        target[:,9,1] -= .025*transfer
    for joint in [8-side, 11-side]:
        target[:, joint, 1] += .11 * rise
        target[:, joint, 2] += .08 * rise
    return target


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("anchor", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--seed", type=int, default=261139000)
parser.add_argument("--hint-stride", type=int, default=1)
parser.add_argument("--pairs", type=int, default=1)
parser.add_argument("--spatial-scale", type=float, default=1.0)
parser.add_argument("--trunk-support",action="store_true",help="Guide chest and pelvis farther over the requested stance shoe.")
parser.add_argument("--transfer-advance",type=float,default=0.,help="Advance the pelvis and chest transfer by this many seconds; keep the foot path and return timing fixed")
parser.add_argument("--replay-guides",type=Path,help="Synchronized left/right joint paths transferred from actuated replays")
args = parser.parse_args()
if args.trunk_support and args.replay_guides:
    parser.error("Choose a single guide source")
if not 0 <= args.transfer_advance <= .8 or (args.transfer_advance and not args.trunk_support):
    parser.error("A transfer advance requires trunk support and a value between 0 and 0.8 seconds")
if args.hint_stride < 1 or args.pairs < 1 or args.spatial_scale <= 0:
    parser.error("hint stride and pairs must be positive")
if subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() != CODE or digest(CHECKPOINT) != HASH:
    raise ValueError("Unexpected source revision or checkpoint")
sys.path.insert(0, str(Path.cwd()))
if "float" not in vars(np):
    np.float = float
# CMDM imports a mesh renderer and CLIP package on import. This joint-only runner
# uses the equivalent CLIP text tower and never requests SMPL vertices.
mesh = ModuleType("model.rotation2xyz")
mesh.Rotation2xyz = lambda **kwargs: SimpleNamespace(smpl_model=torch.nn.Identity())
sys.modules["clip"] = ModuleType("clip")
sys.modules["model.rotation2xyz"] = mesh
from utils.model_util import CMDM, create_gaussian_diffusion, get_model_args
from model.cfg_sampler import ClassifierFreeSampleModel
from data_loaders.humanml.scripts.motion_process import recover_from_ric

spec = SimpleNamespace(dataset="humanml", latent_dim=512, layers=8, cond_mode="both_text_spatial",
                       cond_mask_prob=.1, arch="trans_enc", emb_trans_dec=False, noise_schedule="cosine",
                       sigma_small=True, lambda_vel=0, lambda_rcxyz=0, lambda_fc=0)
prompts = ["Stand on your left leg, lift your right foot, hold it still and lower it.",
           "Stand on your right leg, lift your left foot, hold it still and lower it."]
prompts *= args.pairs
batch = len(prompts)
config = dict(revision=CLIP, local_files_only=True)
name = "openai/clip-vit-base-patch32"
tokenizer = CLIPTokenizer.from_pretrained(name, **config)
text_model = CLIPTextModelWithProjection.from_pretrained(name, **config).cuda().eval()
tokens = tokenizer(prompts, padding=True, truncation=True, max_length=22, return_tensors="pt").to("cuda")
with torch.no_grad():
    embeddings = text_model(**tokens).text_embeds


class JointCMDM(CMDM):
    def load_and_freeze_clip(self, clip_version):
        return torch.nn.Identity()

    def encode_text(self, raw_text):
        if list(raw_text) != prompts:
            raise ValueError("Unexpected conditioning")
        return embeddings


net = JointCMDM(**get_model_args(spec, SimpleNamespace(dataset=SimpleNamespace())))
net.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True), strict=True)
net.cuda()
net.eval()
model = ClassifierFreeSampleModel(net)
diff = create_gaussian_diffusion(spec)
if args.spatial_scale != 1:
    original_scale = diff.calc_grad_scale
    diff.calc_grad_scale = lambda mask: args.spatial_scale * original_scale(mask)
anchor = np.load(args.anchor)["positions_y_up"][0]
targets = np.stack([hints(anchor, side,args.trunk_support,args.transfer_advance) for side in [0, 1]*args.pairs])
joints = [0, 7, 8, 10, 11]
if args.trunk_support:
    joints.append(9)
guide_hash = None
if args.replay_guides:
    guide_hash = digest(args.replay_guides)
    with np.load(args.replay_guides) as data:
        paths = data["targets"]
        joints = data["joints"].tolist()
        np.testing.assert_allclose(data["time_s"],np.arange(196)/20)
        if paths.shape != (2,196,22,3) or not np.isfinite(paths).all():
            raise ValueError("Invalid measured guide")
        targets = np.tile(paths.astype(np.float32), (args.pairs,1,1,1))
normalized = (targets.reshape(batch,196,66) - diff.raw_mean.numpy()) / diff.raw_std.numpy()
hint = np.zeros_like(targets)
ticks = np.unique(np.r_[np.arange(0, 196, args.hint_stride), 195])
for joint in joints:
    hint[:,ticks,joint] = normalized.reshape(targets.shape)[:,ticks,joint]
conditions = dict(text=prompts, hint=torch.from_numpy(hint.reshape(batch,196,66)).float().cuda(),
                  scale=torch.full((batch,), 2.5, device="cuda"))
torch.manual_seed(args.seed)
with torch.no_grad():
    sample = diff.p_sample_loop(model, (batch,263,1,196), clip_denoised=False,
                                model_kwargs={"y": conditions}, progress=True)
    features = sample[:,:,0,:].transpose(1,2) * diff.std + diff.mean
    pose = recover_from_ric(features, 22).cpu().numpy()
if pose.shape != (batch,196,22,3) or not np.isfinite(pose).all():
    raise ValueError("Invalid joint sequence")
stats = sorted(Path("dataset/HumanML3D").glob("*.npy")) + sorted(Path("dataset/humanml_spatial_norm").glob("*.npy"))
for i, side in enumerate(["left", "right"]*args.pairs):
    folder = args.output / (side+"-stance") / f"{args.seed}-{i}"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder/"motion.npz", positions_y_up=pose[i], features=features[i].cpu().numpy(),
                        hint_xyz=targets[i][:,joints], hint_joints=joints, hint_ticks=ticks)
    info = dict(model="OmniControl", source_commit=CODE, checkpoint_sha256=HASH, clip_revision=CLIP,
                stats={str(p): digest(p) for p in stats}, anchor_sha256=digest(args.anchor),
                prompt=prompts[i], seed=args.seed, batch_index=i, batch_size=batch, fps=20, frames=196,
                spatial_hints="pelvis, both ankles and toes"+(", chest" if args.trunk_support else ""),trunk_support=args.trunk_support, hint_stride=args.hint_stride, spatial_scale=args.spatial_scale, cfg=2.5, steps=1000,
                torch=str(torch.__version__), gpu=torch.cuda.get_device_name())
    if guide_hash:
        info.update(spatial_hints="MuJoCo replay transferred to HumanML lengths",guides_sha256=guide_hash,guide_stance=side)
    if args.transfer_advance:
        info["transfer_advance_s"]=args.transfer_advance
    (folder/"generation.json").write_text(json.dumps(info, indent=2)+"\n")
