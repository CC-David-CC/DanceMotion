"""Generate full DART BABEL proposals using predicted joints and an explicit standing prefix."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle

import clip
import numpy as np
import torch
import torch.nn.functional as F

from dart_weight_check import models
from dart_leg_guidance import registered_legs,stature_ratio

STAND = Path('data/stand.pkl')
STATS = Path('data/seq_data_zero_male/mean_std_h2_f8.pkl')
REST = Path('data/kimodo-smplx22-joints.p')
PARENTS = [-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19]
SLOTS = slice(144, 210)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def matrix_from_six(x):
    first = F.normalize(x[..., :3], dim=-1)
    second = F.normalize(x[..., 3:] - (first*x[..., 3:]).sum(-1, keepdim=True)*first, dim=-1)
    return torch.stack([first, second, torch.cross(first, second, dim=-1)], dim=-2)


def six(rotation):
    return rotation[..., :2, :].flatten(-2)


def frame(history, pelvis_offset):
    """Re-express two predicted history frames in the first pelvis/hip coordinate frame."""
    local = history.clone()
    batch = len(local)
    xyz = local[..., SLOTS].reshape(batch, 2, 22, 3)
    origin = xyz[:, 0, 0].clone()
    side = xyz[:, 0, 2] - xyz[:, 0, 1]
    side[:, 2] = 0
    side = F.normalize(side, dim=-1)
    up = torch.zeros_like(side)
    up[:, 2] = 1
    axes = torch.stack([side, torch.cross(up, side, dim=-1), up], dim=-1)
    turn = axes.transpose(-1,-2)[:,None]
    local[..., :3] = (history[..., :3] + pelvis_offset - origin[:,None]) @ axes - pelvis_offset
    local[..., 3:9] = six(turn @ matrix_from_six(history[..., 3:9]))
    local[..., 135:138] = history[..., 135:138] @ axes
    local[..., 138:144] = six(turn @ matrix_from_six(history[..., 138:144]) @ axes[:,None])
    xyz[:] = torch.einsum('btji,bik->btjk', xyz-origin[:,None,None], axes)
    local[..., 210:] = torch.einsum('btji,bik->btjk',history[...,210:].reshape(batch,2,22,3),axes).flatten(2)
    torch.testing.assert_close(xyz @ axes[:,None].transpose(-2,-1) + origin[:,None,None],
                               history[..., SLOTS].reshape(batch,2,22,3), atol=2e-6,rtol=1e-5)
    return local, axes, origin


def standing_prefix(offset,rig_prefix):
    with STAND.open('rb') as stream:
        pose = pickle.load(stream)
    rest = torch.load(REST,weights_only=True).cuda()
    aa = np.column_stack((pose['global_orient'],pose['body_pose']))[:3].reshape(-1,3)
    if rig_prefix is not None:
        with np.load(rig_prefix) as rig:
            aa=rig['rotvec'].reshape(66,3)
        pose['transl']=np.repeat(pose['transl'][:1],3,axis=0)
    x,y,z = torch.from_numpy(aa).double().T
    zero = torch.zeros_like(x)
    skew = torch.stack([zero,-z,y,z,zero,-x,-y,x,zero],dim=1).reshape(-1,3,3)
    rot = torch.linalg.matrix_exp(skew).float().cuda().reshape(3,22,3,3)
    trans = torch.as_tensor(pose['transl'][:3],device='cuda',dtype=rot.dtype)
    xyz = [trans+offset]
    world = [rot[:,0]]
    for j, parent in enumerate(PARENTS[1:],1):
        xyz.append(xyz[parent] + world[parent] @ (rest[j]-rest[parent]))
        world.append(world[parent] @ rot[:,j])
    xyz = torch.stack(xyz,dim=1)
    features = torch.cat([trans[:2],six(rot[:2]).flatten(1),trans.diff(dim=0),
                          six(rot[1:,0] @ rot[:-1,0].transpose(-2,-1)),xyz[:2].flatten(1),
                          xyz.diff(dim=0).flatten(1)],dim=-1)
    return frame(features[None],offset)


def sample(denoiser, history, text, noises):
    # DART's ten-step cosine DDPM, x0 prediction and fixed-small posterior variance.
    c = np.cos((np.arange(11)/10 + .008)/1.008*np.pi/2)**2
    beta = np.minimum(1-c[1:]/c[:-1], .999)
    alpha = np.cumprod(1-beta)
    x = noises[0]
    for i in reversed(range(10)):
        t = torch.full((len(x),),i,device=x.device,dtype=torch.long)
        y = dict(history_motion_normalized=history,text_embedding=text)
        pred = denoiser(x,t,y=y)
        null = denoiser(x,t,y=dict(**y,uncond=True))
        x0 = null + 5*(pred-null)
        if i == 0:
            return x0
        prev = alpha[i-1]
        x = (np.sqrt(prev)*beta[i]*x0 + np.sqrt(1-beta[i])*(1-prev)*x)/(1-alpha[i])
        x += np.sqrt(beta[i]*(1-prev)/(1-alpha[i]))*noises[10-i]


def phrases(key):
    if key.endswith('-stance'):
        side = key.split('-')[0]
        other = 'right' if side=='left' else 'left'
        return ([f'Stand still on both feet.']*5 +
                [f'Shift your weight onto your {side} foot and lift your {other} foot.']*8 +
                [f'Balance still on your {side} leg with your {other} foot off the floor.']*17 +
                [f'Lower your {other} foot and stand still on both feet.']*8)
    text = {'stand':'Stand still with your arms down.', 'right-wave':'Stand in place and wave your right hand twice.',
            'raise-left':'Stand still and raise your left arm above your shoulder.',
            'raise-right':'Stand still and raise your right arm above your shoulder.',
            'open-arms':'Stand still and open both arms out to the sides.'}
    return [text[key]]*38


def guide_standing_latent(vae, latent, history, target, slots, mean, std, steps, arm_target=None, leg_constraint=None):
    """Fit the sampled motion latent to the specified planted landmarks while retaining the arm phrase."""
    initial = latent.detach()
    pose_slice = slice(144,210)
    def joints(z):
        raw = vae.decode(z.transpose(0,1),history,8,scale_latent=True)*std+mean
        return raw[...,pose_slice].reshape(len(z),8,22,3)
    def arm_vectors(x):
        return x[:,:,[18,19,20,21]]-x[:,:,[16,17,16,17]]
    original_arms = arm_vectors(joints(initial)) if arm_target is None else arm_target
    arm_weight = .15 if arm_target is None else 1.
    with torch.enable_grad():
        z = initial.clone().requires_grad_()
        opt = torch.optim.Adam([z],lr=.045)
        for _ in range(steps):
            x = joints(z)
            residual = x[:,:,slots] - target[:,None]
            loss = residual.square().mean() + arm_weight*(arm_vectors(x)-original_arms).square().mean() + .00001*(z-initial).square().mean()
            if leg_constraint is not None:
                turn,shift,rest,stature,goal=leg_constraint
                in_prefix=x @ turn[:,None]+shift[:,None,None]
                difference=registered_legs(in_prefix,rest,stature)-goal
                loss=loss+3*difference.square().mean()+.3*difference.square().sum(-1).amax(dim=(1,2)).mean()
            opt.zero_grad()
            z.grad, = torch.autograd.grad(loss,z)
            opt.step()
    return z.detach()


@torch.no_grad()
def generate(out, seed, count, phrase_file=None, planted_steps=0, rig_prefix=None, upright=False, arm_guide=None, ease_arm_guide=False, prompt=None, action_name=None, leg_rig=None, mirror_arm_guide=False, return_arm_guide=False):
    actions = ['left-stance','right-stance','stand','raise-left','raise-right','open-arms','right-wave']
    if prompt is not None:
        if action_name not in actions or not prompt.strip():
            raise ValueError('A typed test needs a nonempty instruction and a supported evaluation action')
        actions=[action_name]
        schedules=[[prompt]*38]
    elif phrase_file is None:
        schedules = [phrases(action) for action in actions]
    else:
        requested = json.loads(phrase_file.read_text())
        if not requested or set(requested)-set(actions):
            raise ValueError('Each schedule needs a known action for evaluation')
        actions = list(requested)
        schedules = []
        for action in actions:
            schedule = []
            for blocks, sentence in requested[action]:
                if type(blocks) is not int or blocks<1 or not isinstance(sentence,str) or not sentence.strip():
                    raise ValueError('Expected a positive block count and a written cue')
                schedule.extend([sentence]*blocks)
            if len(schedule)!=38:
                raise ValueError('Each ten-second test needs 38 eight-frame blocks')
            schedules.append(schedule)
    if planted_steps and any(a.endswith('-stance') for a in actions):
        raise ValueError('Double support guidance is for the planted basic actions')
    out.mkdir(parents=True,exist_ok=False)
    with STATS.open('rb') as stream:
        mean, std = [a.cuda() for a in pickle.load(stream)]
    pelvis_offset = (mean[...,144:147]-mean[...,:3]).reshape(3)
    initial, axes, origin = standing_prefix(pelvis_offset,rig_prefix)
    b = len(actions)*count
    axes,origin = axes.repeat(b,1,1), origin.repeat(b,1)
    guide_vectors = None
    guide_family = None
    if arm_guide:
        if len(actions)!=1 or not planted_steps:
            raise ValueError('An arm guide requires one planted action')
        source_meta = json.loads((arm_guide.parent/'generation.json').read_text())
        guide_family = source_meta.get('guide_family_sha256',source_meta['sha256'])
        guide_action = actions[0]
        if mirror_arm_guide:
            guide_action = {'raise-left':'raise-right','raise-right':'raise-left'}[guide_action]
        if source_meta['action'] != guide_action or source_meta['sha256'] != digest(arm_guide):
            raise ValueError('Arm guide must match its source action and recorded hash')
        with np.load(arm_guide) as f:
            yup=f['positions_y_up']
            world=torch.from_numpy(yup[..., [0,2,1]]*[1,-1,1]).to(axes)
            if world.shape!=(306,22,3):
                raise ValueError('Expected a 306-sample DART guide')
            offsets=world[2:,[18,19,20,21]]-world[2:,[16,17,16,17]]
            # Use one heading registration for the entire guide.
            src_axes=torch.from_numpy(f['world_axes'][0]).to(axes)
            local_vectors=offsets @ src_axes
            if mirror_arm_guide:
                # Swap elbow and wrist pairs and reflect the guide's anatomical lateral axis.
                local_vectors=local_vectors[:,[1,0,3,2]].clone()
                local_vectors[...,0]*=-1
            guide_vectors=local_vectors @ axes[0].T
    prefix_axes, prefix_origin=axes.clone(),origin.clone()
    if leg_rig:
        with np.load(leg_rig) as f:
            rest=torch.from_numpy(f['rest']).to(axes)
        calibration=initial[0,0,SLOTS].reshape(22,3)
        stature=stature_ratio(calibration,rest)
        leg_goal=registered_legs(calibration,rest,stature)
    history = ((initial-mean)/std).repeat(b,1,1)
    denoiser,vae = models()
    encoder,_ = clip.load('ViT-B/32', device='cuda')
    vocab = sorted({t for schedule in schedules for t in schedule})
    encoded = dict(zip(vocab,encoder.encode_text(clip.tokenize(vocab).cuda()).float()))
    generator = torch.Generator(device='cuda').manual_seed(seed)
    features, rotations, origins, xyz = [], [], [], []
    seed_joints = initial[...,SLOTS].reshape(1,2,22,3) @ axes[:,None].transpose(-2,-1) + origin[:,None,None]
    slots = [0,1,2,3,4,5,6,7,8,9,10,11,12,15] if upright else [0,7,8,10,11]
    raw_latents, final_latents, histories = [], [], []
    if ease_arm_guide:
        # The published arm guide starts in its own standing pose. Ease from
        # this rig's actual starting arms during the first second of standing.
        initial_arm=seed_joints[0,-1,[18,19,20,21]]-seed_joints[0,-1,[16,17,16,17]]
        u=(torch.arange(1,len(guide_vectors)+1,device='cuda')/30).clamp(0,1)
        blend=(u**3*(10-15*u+6*u*u))[:,None,None]
        if return_arm_guide:
            remaining=torch.arange(len(guide_vectors)-1,-1,-1,device='cuda')/30
            u=remaining.clamp(0,1)
            blend=blend*(u**3*(10-15*u+6*u*u))[:,None,None]
        guide_vectors=initial_arm[None]+blend*(guide_vectors-initial_arm[None])
    for block in range(38):
        text = torch.stack([encoded[s[block]] for s in schedules]).repeat_interleave(count,dim=0)
        noise = torch.randn(10,count,1,256,device='cuda',generator=generator).repeat(1,len(actions),1,1)
        latent = sample(denoiser,history,text,noise)
        raw_latents.append(latent.cpu())
        histories.append(history.cpu())
        if planted_steps:
            anchors = (seed_joints[:,0,slots]-origin[:,None]) @ axes
            arm_target = None
            if guide_vectors is not None:
                part = guide_vectors[8*block:8*(block+1)]
                arm_target = torch.einsum('tji,bik->btjk',part,axes)
            constraint=None
            if leg_rig:
                turn=axes.transpose(-2,-1) @ prefix_axes
                shift=torch.einsum('bi,bij->bj',origin-prefix_origin,prefix_axes)
                constraint=(turn,shift,rest,stature,leg_goal)
            latent = guide_standing_latent(vae,latent,history,anchors,slots,mean,std,planted_steps,arm_target,constraint)
        final_latents.append(latent.cpu())
        future = vae.decode(latent.transpose(0,1),history,8,scale_latent=True)*std+mean
        pos = future[...,SLOTS].reshape(b,8,22,3) @ axes[:,None].transpose(-2,-1) + origin[:,None,None]
        if not torch.isfinite(future).all():
            raise ValueError('Nonfinite generated motion')
        xyz.append(pos.cpu()); features.append(future.cpu()); rotations.append(axes.cpu()); origins.append(origin.cpu())
        local, new_axes, new_origin = frame(future[:,-2:],pelvis_offset)
        history = (local-mean)/std
        origin = origin + (axes @ new_origin.unsqueeze(-1)).squeeze(-1)
        axes = axes @ new_axes
    raw_latents = torch.stack(raw_latents,dim=1).numpy()
    final_latents = torch.stack(final_latents,dim=1).numpy()
    histories = torch.stack(histories,dim=1).numpy()
    features = torch.stack(features,dim=1).numpy()
    origins = torch.stack(origins,dim=1).numpy()
    rotations = torch.stack(rotations,dim=1).numpy()
    world = torch.cat([seed_joints.cpu(),*xyz],dim=1).numpy()
    for i in range(b):
        action=schedules[i//count]
        folder=out/actions[i//count]/f'{seed}-{i%count:02d}'
        folder.mkdir(parents=True)
        yup=world[i][...,[0,2,1]].copy()
        yup[...,2]*=-1
        np.savez_compressed(folder/'motion.npz',positions_y_up=yup,native_features=features[i],
                            world_axes=rotations[i],world_origins=origins[i],input_history=histories[i],
                            sampled_latent=raw_latents[i],final_latent=final_latents[i],initial_features=initial.cpu().numpy()[0])
        meta=dict(prompt=' '.join(dict.fromkeys(action)),block_prompts=action,seed=seed,batch_index=i%count,
                  fps=30,frames=306,history_frames=2,blocks=38,action=actions[i//count],sha256=digest(folder/'motion.npz'))
        (folder/'generation.json').write_text(json.dumps(meta,indent=2)+'\n')
    manifest=dict(seed=seed,samples_per_prompt=count,actions=actions,planted_steps=planted_steps,guided_joint_ids=slots if planted_steps else [],ddpm_steps=10,guidance=5,
                  rig_prefix_sha256=digest(rig_prefix) if rig_prefix else None,initial_pose=str(STAND),initial_pose_sha256=digest(STAND),normalization_sha256=digest(STATS),
                  rest_joint_asset='https://github.com/nv-tlabs/kimodo/blob/e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954/kimodo/assets/skeletons/smplx22/joints.p',
                  rest_joint_sha256=digest(REST),calibration_pelvis_offset_m=pelvis_offset.tolist(),
                  ease_arm_guide=ease_arm_guide,mirror_arm_guide=mirror_arm_guide,return_arm_guide=return_arm_guide,arm_guide=str(arm_guide) if arm_guide else None,
                  arm_guide_sha256=digest(arm_guide) if arm_guide else None,guide_family_sha256=guide_family,
                  leg_rig_sha256=digest(leg_rig) if leg_rig else None,
                  leg_guidance_code_sha256=digest(Path('dart_leg_guidance.py')) if leg_rig else None,
                  method='DART predicted joints. FK prefix from published stand angles and the Kimodo SMPL-X 22 rest joint offsets, with the BABEL mean pelvis-minus-translation. No mesh regression, no floor correction.',
                  generator_sha256=digest(Path(__file__)),model_loader_sha256=digest(Path('dart_weight_check.py')),
                  denoiser_sha256=digest(Path('mld_denoiser/mld_fps_clip_repeat_euler/checkpoint_300000.pt')),
                  vae_sha256=digest(Path('mvae/mvae_fps_clip/checkpoint_200000.pt')),device=torch.cuda.get_device_name())
    (out/'dart_rollout.py').write_bytes(Path(__file__).read_bytes())
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--seed',type=int,default=261140060)
    parser.add_argument('--samples',type=int,default=8)
    parser.add_argument('--phrases',type=Path,help='JSON of action names to [eight-frame block count, written cue] pairs')
    parser.add_argument('--planted-steps',type=int,default=0,help='Latent fitting updates per block for double-support actions')
    parser.add_argument('--rig-prefix',type=Path,help='Use an independently fitted standing pose to initialize the generator')
    parser.add_argument('--upright',action='store_true',help='Include bilateral knees, hips, spine, neck and head in standing guidance')
    parser.add_argument('--arm-guide',type=Path,help='Source-screened DART motion providing shoulder-relative elbow and wrist paths')
    parser.add_argument('--return-arm-guide',action='store_true',help='Guide the wrists and elbows back to their starting offsets over the last second')
    parser.add_argument('--mirror-arm-guide',action='store_true',help='Reflect the opposite arm-raise guide in the starting anatomical frame')
    parser.add_argument('--ease-arm-guide',action='store_true',help='Blend the arm cue from the installed generator prefix over the initial second of standing')
    parser.add_argument('--prompt',help='Send this exact written instruction to every motion block')
    parser.add_argument('--action',help='Action to score when using --prompt')
    parser.add_argument('--leg-rig',type=Path,help='Constrain the decoded pose after lower-body registration to the declared rig')
    args=parser.parse_args()
    if args.return_arm_guide and (not args.ease_arm_guide or args.action not in ('open-arms','raise-left','raise-right')):
        parser.error('Returning arms requires an eased arm guide and a returning action')
    if args.mirror_arm_guide and (not args.arm_guide or args.action not in ('raise-left','raise-right')):
        parser.error('A mirrored guide requires a typed left or right arm raise')
    if args.leg_rig and not args.planted_steps:
        parser.error('Rig guidance needs planted latent fitting')
    if (args.prompt is None)!=(args.action is None) or (args.prompt is not None and args.phrases is not None):
        parser.error('Pair --prompt with --action, or use a phrase schedule')
    if args.ease_arm_guide and not args.arm_guide:
        parser.error('Easing needs an arm guide')
    if args.upright and not args.planted_steps:
        parser.error('Standing guidance needs a positive update count')
    if args.samples<1 or args.planted_steps<0:
        parser.error('Need positive samples and nonnegative update count')
    generate(args.output,args.seed,args.samples,args.phrases,args.planted_steps,args.rig_prefix,args.upright,args.arm_guide,args.ease_arm_guide,args.prompt,args.action,args.leg_rig,args.mirror_arm_guide,args.return_arm_guide)
