"""Compare a single balance instruction with five timed instructions using CLoSD's DiP planner."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

from balance_prompt import stance_from_text

import numpy as np
import torch

np.float = float  # The pinned HumanML quaternion module uses this historical alias.
from closd.diffusion_planner.data_loaders.humanml.scripts.motion_process import recover_from_ric, recover_root_rot_pos
from closd.diffusion_planner.data_loaders.humanml.common.quaternion import qrot, qinv
from closd.diffusion_planner.data_loaders.humanml.scripts.motion_process_torch import extract_features_t2m
from closd.diffusion_planner.utils.model_util import create_model_and_diffusion, load_model_wo_clip
from closd.diffusion_planner.utils.sampler_util import ClassifierFreeSampleModel

WEIGHTS = Path('closd/diffusion_planner/save/DiP_no-target_10steps_context20_predict40/model000200000.pt')
ENCODER = Path('distilbert/distilbert-base-uncased')
STATS = Path('data/dataset/HumanML3D')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def instructions(side, phased):
    free = 'right' if side == 'left' else 'left'
    complete = f'Stand on your {side} leg, lift your {free} foot, hold it still and lower it.'
    if not phased:
        return [complete] * 5
    hold = f'The person balances motionless on their {side} foot with their {free} knee raised.'
    return [f'The standing person shifts their weight onto their {side} foot.',
            f'The person lifts their {free} knee and balances on their {side} foot.',
            hold, hold, f'The person puts their {free} foot down and stands still on both feet.']


def refine_window(model, conditions, latent, past, goals, slots, mean, std, steps, stance_indices=None, rig=None):
    # Alter only the noise presented to the last denoising call. The frozen
    # network predicts every feature of every output frame, including contacts.
    t = torch.zeros(len(latent), dtype=torch.long, device=latent.device)
    with torch.enable_grad():
        z = latent.detach().clone().requires_grad_(True)
        optimizer = torch.optim.Adam([z], lr=.045)
        for iteration in range(steps):
            proposal = model(z, t, y=conditions)
            seq = torch.cat([past, proposal], dim=-1)[:, :, 0].transpose(1, 2) * std + mean
            decoded = recover_from_ric(seq, 22)
            error = decoded[:, -goals.shape[1]:, slots] - goals
            loss = error.square().mean() * (len(slots)/5) + .00002 * (z-latent).square().mean()
            if stance_indices is not None:
                shoe = error.index_select(2, stance_indices)
                loss = loss + 8 * shoe[..., [0,2]].square().mean()
            if rig is not None:
                from dip_rig_guidance import register
                poses = decoded[:,rig["prefix_frames"]:]
                # Keep the original first generated frame for the one-time registration.
                ends = torch.cat((poses[:,:1], poses[:,-goals.shape[1]:]), dim=1)
                start = poses.shape[1]-goals.shape[1]
                bodies = rig.get("family", [rig])
                differences = []
                for body in bodies:
                    physical = register(ends,body["rest"],rig["neutral"],body["head"])[:,1:]
                    differences.append(physical-body["goal"][start:start+goals.shape[1]])
                # Average across rigs; keep each member's worst endpoints visible in the peak loss.
                difference = torch.stack(differences,dim=1)
                squared = difference.square().sum(-1)
                loss = loss + 24*difference.square().mean() + 2*squared.amax(dim=-1).mean()
                if rig.get("peak_priority"):
                    distances=squared.flatten(2)
                    loss=loss+12*distances.topk(16,dim=-1).values.mean()
                    optimizer.param_groups[0]["lr"]=.004+.041*(1-iteration/steps)**2
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        optimized = z.detach()
    return model(optimized, t, y=conditions), optimized


def load_planner(compare_targets):
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    weights = WEIGHTS
    expected = '9d667b9124e57a5906a3fd3ce45934a2df0e475bc57395dd63bb76e3641491b3'
    if compare_targets:
        weights = WEIGHTS.parents[1]/'DiP_multi-target_10steps_context20_predict40/model000300000.pt'
        expected = '3ca68ae54975946b3fe5c6cd64a6eafc439b5fc43c166bc9a98d1c43aeef6618'
    if commit != 'd8950bdb78312fcd2844f336b3fc079e7368c87f' or sha(weights) != expected:
        raise ValueError('Unexpected CLoSD source or DiP weights')
    config = weights.with_name('args.json')
    args = SimpleNamespace(**json.loads(config.read_text()))
    model, sampler = create_model_and_diffusion(args, SimpleNamespace(dataset=SimpleNamespace()))
    checkpoint = torch.load(weights, map_location='cpu', weights_only=True)
    load_model_wo_clip(model, checkpoint['model_avg'])
    model = ClassifierFreeSampleModel(model.cuda().eval())
    model.requires_grad_(False)
    mean, std = (torch.from_numpy(np.load(STATS / name)).cuda() for name in ('Mean.npy', 'Std.npy'))
    return commit, weights, config, args, model, sampler, mean, std


@torch.no_grad()
def generate(guide, destination, compare_targets, refine_steps, cue_test=False, torso_guide=None, prompt=None, seed=None, samples=1, full_body=False, stance_priority=False, rig_reference=None, peak_priority=False, family_reference=None, stance_prefix=False, prefix_only=False, feet_only=False, weight_shift=False):
    commit, weights, config, args, model, sampler, mean, std = load_planner(compare_targets)
    # Share one measured initial stance across prompts. The same standing prefix
    # starts both sides. The generated suffix alone is submitted for scoring.
    prefix_side = int(stance_prefix and stance_from_text(prompt) == 'right')
    with np.load(guide) as z:
        guides = torch.from_numpy(z['targets']).float().cuda()
        pose = guides[prefix_side:prefix_side+1, :args.context_len+1]
        if prefix_only and guides.shape[1]!=args.context_len+1:
            raise ValueError('Prefix-only input must end at the last standing-prefix pose')
        prefix_source = z['prefix_source'].item() if 'prefix_source' in z else 'first 21 measured left-rig poses from solved-guides'
    features, _ = extract_features_t2m(pose.clone(), fix_ik_bug=True)
    slots = [7,8,10,11] if feet_only else [0,7,8,10,11]
    if weight_shift:
        slots = [7,8,10,11,0,9,15]
    frame_zero = recover_from_ric(features, 22)[:, 0, slots]
    if torso_guide is not None:
        with np.load(torso_guide) as corrected:
            upper = torch.from_numpy(corrected['targets']).float().cuda()
        torch.testing.assert_close(upper[:,:,slots], guides[:,:,slots], atol=0, rtol=0)
        upper_features, _ = extract_features_t2m(upper[prefix_side:prefix_side+1,:args.context_len+1].clone(), fix_ik_bug=True)
        extra_slots = [9,15]  # HumanML chest and head
        if full_body:
            # The twenty scored landmarks omit the two HumanML collar slots.
            extra_slots = [i for i in range(22) if i not in (*slots,13,14)]
        frame_zero = torch.cat([frame_zero,recover_from_ric(upper_features,22)[:,0,extra_slots]],dim=1)
        slots += extra_slots
        guides = upper
    # With two poses the encoder returns its first pose's world-to-local rotation.
    _, first = extract_features_t2m(pose[:, :2].clone(), fix_ik_bug=True)
    initial_facing = first['r_rot']
    if not torch.isfinite(features).all() or features.shape != (1, 20, 263):
        raise ValueError('Invalid standing prefix')
    initial = ((features - mean) / std).transpose(1, 2).unsqueeze(2)
    sides = ['left', 'right'] * 12
    if prompt is not None:
        sides = [stance_from_text(prompt)] * samples
    guide_indices = torch.tensor([int(side == 'right') for side in sides], device='cuda')
    shoe_slots = None
    if stance_priority or feet_only or weight_shift:
        side = int(sides[0] == 'right')
        shoe_slots = torch.tensor([slots.index(7+side), slots.index(10+side)], device='cuda')
    rig=None
    if rig_reference:
        with np.load(rig_reference) as archive:
            reference_side = archive["stance"].item() if "stance" in archive else "left"
            if archive["guide_sha256"].item()!=sha(torso_guide) or sides[0]!=reference_side:
                raise ValueError("The rig reference must match the calibrated guide and requested stance")
            rig={k:torch.from_numpy(archive[k]).float().cuda() for k in ("rest","neutral","head","goal")}
            rig["prefix_frames"]=args.context_len
            rig["peak_priority"]=peak_priority
    if family_reference:
        with np.load(family_reference) as archive:
            if archive["builds"].tolist()!=["mri-small","mri-baseline","mri-large"]:
                raise ValueError("Expected three ordered adult rigs")
            np.testing.assert_allclose(archive["time_s"],np.arange(200)/20,atol=1e-8)
            np.testing.assert_allclose(archive["neutral"],rig["neutral"].cpu().numpy(),atol=1e-7)
            rig["family"]=[{k:torch.as_tensor(archive[k][i],dtype=torch.float32,device='cuda')
                            for k in ("rest","head","goal")} for i in range(3)]
    shape = (len(sides), 263, 1, args.pred_len)
    weights_info = dict(checkpoint_sha256=sha(weights), source_commit=commit, checkpoint_member='model_avg',
                        config_sha256=sha(config), stats={p.name: sha(p) for p in STATS.glob('*.npy')},
                        encoder_files={p.name: sha(p) for p in ENCODER.iterdir() if p.is_file()},
                        prefix_sha256=sha(guide), prefix_source=prefix_source,
                        prefix_features=20, future_context='previous planner output', cfg=5,
                        steps=sampler.num_timesteps, torch=str(torch.__version__), gpu=torch.cuda.get_device_name())
    modes = [('dip-full', False, False), ('dip-phased', True, False)]
    if compare_targets:
        modes = [('dip-target-control', True, False), ('dip-foot-targets', True, True)]
    if refine_steps:
        modes = [(f'dip-dense-{refine_steps}', True, False)]
    if torso_guide is not None:
        weights_info['torso_guide_sha256'] = sha(torso_guide)
        modes = [('dip-chest-head', True, False)]
    if cue_test:
        modes = [('dip-cue-matched', True, False), ('dip-cue-reversed', True, False)]
    if prompt is not None:
        request = dict(prompt=prompt, seed=seed, samples=samples, steps=refine_steps,
                       guide_sha256=sha(guide), torso_guide_sha256=sha(torso_guide) if torso_guide else None)
        if stance_prefix:
            request['prefix_stance'] = sides[0]
            weights_info['prefix_stance'] = sides[0]
        if prefix_only:
            request['prefix_only']=weights_info['prefix_only']=True
        if full_body or feet_only or weight_shift:
            request["guided_slots"] = slots
        if weight_shift:
            request['weight_shift']=True
        if feet_only:
            request['feet_only']=True
        if stance_priority or feet_only or weight_shift:
            request["additional_stance_horizontal_mse_weight"] = 8
        if rig_reference:
            request.update(rig_reference_sha256=sha(rig_reference),rig_mse_weight=24,rig_worst_joint_weight=2)
        if family_reference:
            request.update(family_reference_sha256=sha(family_reference),rig_loss_bodies=3)
            weights_info['family_reference_sha256']=sha(family_reference)
        if peak_priority:
            request.update(rig_worst_16_weight=12,final_learning_rate=.004)
        key = hashlib.sha256(json.dumps(request,sort_keys=True).encode()).hexdigest()[:20]
        modes = [('dip-prompt-'+key, False, False)]
    for name, phased, apply_targets in modes:
        directory = destination / name
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(directory/'prefix.npz', xyz=pose.cpu().numpy(), features=features.cpu().numpy())
        prompt_sides = sides
        if name == 'dip-cue-reversed':
            prompt_sides = ['right' if side == 'left' else 'left' for side in sides]
        schedule = [instructions(side, phased) for side in prompt_sides]
        seeds = (261140002,) if cue_test else (261140000, 261140001)
        if prompt is not None:
            schedule = [[prompt]*5 for _ in sides]
            seeds = (seed,)
            (directory/'request.json').write_text(json.dumps(request,indent=2)+'\n')
        for seed in seeds:
            torch.manual_seed(seed)
            prefix = initial.repeat(len(sides), 1, 1, 1)
            segments = []
            target_log = []
            noise_log = []
            dense_log = []
            unrefined_log = []
            for block in range(5):
                prompts = [seq[block] for seq in schedule]
                conditions = dict(text=prompts, text_embed=model.encode_text(prompts), prefix=prefix,
                                  mask=torch.ones((len(sides), 1, 1, args.pred_len), dtype=torch.bool, device='cuda'),
                                  scale=torch.full((len(sides),), 5., device='cuda'))
                if compare_targets:
                    # HumanML targets are expressed in the new suffix's initial
                    # horizontal root frame. Reconstruct this frame from all past
                    # features, retaining the displacement encoded by its last tick.
                    history = torch.cat([initial.repeat(len(sides), 1, 1, 1), *segments], dim=-1)
                    past = history[:, :, 0].transpose(1, 2) * std + mean
                    extended = torch.cat([past, past[:, -1:]], dim=1)
                    rotations, roots = recover_root_rot_pos(extended)
                    feet = recover_from_ric(features, 22)[0, -1, [10, 11]].repeat(len(sides), 1, 1)
                    # A level stance foot and an 8 cm rise for the opposite toe.
                    height = (0., .08, .08, .08, 0.)[block]
                    for i, side in enumerate(sides):
                        feet[i, int(side == 'left'), 1] += height
                    origin = roots[:, -1:].clone()
                    origin[..., 1] = 0.
                    rotation = rotations[:, -1:].expand(-1, 2, -1).contiguous()
                    local_feet = qrot(rotation, feet-origin)
                    torch.testing.assert_close(qrot(qinv(rotation), local_feet)+origin, feet)
                    names = model.all_goal_joint_names + ['traj', 'heading']
                    goals = torch.zeros((len(sides), len(names), 3), device='cuda')
                    selected = ['left_foot', 'right_foot'] if apply_targets else []
                    for j, foot in enumerate(['left_foot', 'right_foot']):
                        if apply_targets:
                            goals[:, names.index(foot)] = local_feet[:, j]
                    conditions.update(target_cond=goals, target_joint_names=[selected for _ in sides],
                                      is_heading=torch.zeros(len(sides), dtype=torch.bool, device='cuda'))
                    target_log.append(feet.cpu().numpy())
                final_input = []
                def remember_final(module, inputs):
                    state, tick = inputs
                    if tick[0].item() == 0:
                        final_input.append(state.detach())
                hook = model.register_forward_pre_hook(remember_final) if refine_steps or prefix_only else None
                try:
                    part = sampler.p_sample_loop(model, shape, clip_denoised=False, model_kwargs={'y': conditions})
                finally:
                    if hook is not None:
                        hook.remove()
                if prefix_only:
                    latent,=final_input
                    noise_log.append(torch.stack([latent,latent],dim=1).cpu().numpy())
                if refine_steps:
                    past = torch.cat([initial.repeat(len(sides), 1, 1, 1), *segments], dim=-1)
                    idx = torch.arange(args.pred_len, device='cuda') + args.context_len + block*args.pred_len
                    idx = idx.clamp_max(guides.shape[1]-1)
                    paths = guides[guide_indices]
                    # Rotate the guide displacements to the shared prefix's
                    # horizontal coordinate frame, then add the measured base pose.
                    offsets = paths[:, idx][:, :, slots]-paths[:, :1, slots]
                    quat = initial_facing[:, None, None].expand(*offsets.shape[:-1], 4).contiguous()
                    goals = frame_zero[:, None] + qrot(quat, offsets)
                    latent, = final_input
                    zero = torch.zeros(len(sides), dtype=torch.long, device='cuda')
                    torch.testing.assert_close(model(latent, zero, y=conditions), part[..., args.context_len:], atol=1e-5, rtol=1e-5)
                    fresh, optimized = refine_window(model, conditions, latent, past, goals, slots, mean, std, refine_steps, shoe_slots, rig)
                    unrefined_log.append(part[..., args.context_len:].cpu().numpy())
                    noise_log.append(torch.stack([latent, optimized], dim=1).cpu().numpy())
                    dense_log.append(goals.cpu().numpy())
                    part = torch.cat([prefix, fresh], dim=-1)
                torch.testing.assert_close(part[..., :args.context_len], prefix, rtol=0, atol=0)
                segments.append(part[..., args.context_len:])
                prefix = part[..., -args.context_len:]
            full = torch.cat([initial.repeat(len(sides), 1, 1, 1), *segments], dim=-1)
            native = full[:, :, 0].transpose(1, 2) * std + mean
            joints = recover_from_ric(native, 22)[:, args.context_len:].cpu().numpy()
            if joints.shape != (len(sides), 200, 22, 3) or not np.isfinite(joints).all():
                raise ValueError('Invalid generated positions')
            for idx, side in enumerate(sides):
                folder = directory / (side+'-stance') / f'{seed}-{idx}'
                folder.mkdir(parents=True, exist_ok=True)
                extra = {'toe_endpoints_m': np.stack(target_log)[:, idx]} if target_log else {}
                if prefix_only:
                    extra['final_step_latents']=np.stack([x[idx] for x in noise_log])
                if refine_steps:
                    extra.update(guided_slots=slots, guided_path=np.concatenate(dense_log, axis=1)[idx],
                                 final_step_latents=np.stack([x[idx] for x in noise_log]),
                                 unrefined_blocks=np.stack([x[idx] for x in unrefined_log]))
                np.savez_compressed(folder/'motion.npz', **extra, positions_y_up=joints[idx],
                                    features=native[idx, args.context_len:].cpu().numpy())
                meta = dict(weights_info, model='CLoSD DiP', prompt=prompt if prompt is not None else instructions(prompt_sides[idx], False)[0],
                            guide_side=side, requested_side=prompt_sides[idx],
                            target_feet=apply_targets, latent_updates_per_block=refine_steps, block_prompts=schedule[idx], block_frames=args.pred_len, seed=seed, batch_index=idx,
                            batch_size=len(sides), fps=20, frames=len(joints[idx]))
                (folder/'generation.json').write_text(json.dumps(meta, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefix-only',action='store_true',help='Generate from text and the 21-pose standing prefix with zero future targets')
    parser.add_argument('--weight-shift',action='store_true',help='Fit both shoe paths and the anticipatory pelvis, chest and head path')
    parser.add_argument('--feet-only',action='store_true',help='Fit the two ankle and two toe paths, leaving the pelvis and upper body free')
    parser.add_argument('guide', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--compare-targets', action='store_true')
    parser.add_argument('--refine-steps', type=int, default=0)
    parser.add_argument('--cue-test', action='store_true', help='Matched and reversed text on a fresh seed, with identical spatial guides')
    parser.add_argument('--torso-guide', type=Path, help='Add calibrated chest and head positions to the five-landmark comparison')
    parser.add_argument('--full-body', action='store_true', help='Guide all twenty scored joints with the calibrated physical performance')
    parser.add_argument('--stance-prefix',action='store_true',help='Start from the same measured stance that supplies the movement guide')
    parser.add_argument('--stance-priority', action='store_true', help='Give planar errors of the stance ankle and toe additional weight')
    parser.add_argument('--rig-reference', type=Path, help='Fit decoded joints to the measured small-rig left balance during denoising')
    parser.add_argument('--family-reference',type=Path,help='Match the measured body-specific poses for a shared physical performance')
    parser.add_argument('--peak-priority', action='store_true', help='Reduce the sixteen largest joint/time errors per planning window with a decaying step size')
    parser.add_argument('--prompt', help='Written single-stance balance instruction sent verbatim to each planning window')
    parser.add_argument('--seed', type=int, help='Batch seed for a written instruction')
    parser.add_argument('--samples', type=int, default=1, help='Variations of the written instruction')
    options = parser.parse_args()
    if options.stance_prefix and not options.prompt:
        parser.error('--stance-prefix requires a written stance')
    if options.full_body and (not options.prompt or not options.torso_guide):
        parser.error('--full-body needs a typed prompt and calibrated physical guide')
    if options.stance_priority and not options.full_body:
        parser.error('--stance-priority applies to full-body written balance requests')
    if options.rig_reference and not options.stance_priority:
        parser.error('--rig-reference uses the stance-priority full-body comparison')
    if options.peak_priority and not options.rig_reference:
        parser.error('--peak-priority needs a measured rig reference')
    if options.family_reference and not options.peak_priority:
        parser.error('--family-reference needs rig-space peak guidance')
    if options.prompt is not None:
        if options.cue_test or options.compare_targets or options.seed is None or options.samples<1:
            parser.error('A written balance needs a seed and a positive sample count')
        try:
            stance_from_text(options.prompt)
        except ValueError as error:
            parser.error(str(error))
        if options.refine_steps == 0 and not options.prefix_only:
            options.refine_steps = 180
    elif options.seed is not None or options.samples != 1:
        parser.error('--seed and --samples apply to a written instruction')
    if options.torso_guide and not options.full_body and (options.cue_test or options.refine_steps != 180):
        parser.error('Chest and head comparison requires 180 updates and matched text')
    if options.cue_test and options.refine_steps != 180:
        parser.error('The cue comparison uses the frozen 180-update budget')
    if options.refine_steps < 0 or (options.refine_steps and options.compare_targets):
        parser.error('Use the text-only checkpoint for dense refinement')
    if options.prefix_only and (not options.prompt or options.refine_steps or options.torso_guide or options.full_body):
        parser.error('--prefix-only requires a written prompt and a standing prefix without future guide targets')
    if options.weight_shift and (not options.prompt or options.prefix_only or options.torso_guide or options.feet_only or not options.refine_steps):
        parser.error('--weight-shift requires a written prompt and seven guided landmark paths')
    if options.feet_only and (not options.prompt or options.prefix_only or options.torso_guide or options.full_body or not options.refine_steps):
        parser.error('--feet-only requires a written prompt and foot paths for latent refinement')
    generate(options.guide, options.output, options.compare_targets, options.refine_steps, options.cue_test, options.torso_guide, options.prompt, options.seed, options.samples, options.full_body, options.stance_priority, options.rig_reference, options.peak_priority, options.family_reference, options.stance_prefix, options.prefix_only, options.feet_only, options.weight_shift)
