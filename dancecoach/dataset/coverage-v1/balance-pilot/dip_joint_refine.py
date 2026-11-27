"""Refine all five frozen DiP denoising inputs together using measured targets from three physical rigs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from dip_generate import load_planner, recover_from_ric, sha
from dip_rig_guidance import register


def check_bounds(feedback,certificate):
    bounds=json.loads(certificate.read_text())
    with np.load(feedback) as z:
        builds=z['builds'].tolist()
    expected={(a,b) for i,a in enumerate(builds) for b in builds[i+1:]}
    pairs=bounds['pairs']
    if bounds['goals_sha256']!=sha(feedback) or {(r['builds'][0],r['builds'][1]) for r in pairs}!=expected:
        raise ValueError('The feasibility bounds must correspond to these feedback goals and rig pairs')
    if not pairs or any(r['common_source_check']['lower_mm']>=.001 for r in pairs):
        raise ValueError('Missing or invalid common-source control')
    worst=max(pairs,key=lambda r:r['measured_witness']['lower_mm'])
    peak=worst['measured_witness']['lower_mm']
    if peak>=10:
        raise ValueError(f"Fixed trajectories on {worst['builds']} require at least {peak:.3f} mm of error")


def refine(bank,feedback,output,updates,hold_interval=None,certificate=None):
    if certificate is not None:
        check_bounds(feedback,certificate)
    request=json.loads((bank/'request.json').read_text())
    verified=json.loads((bank/'model-replay.json').read_text())
    _,weights,_,args,model,_,mean,std=load_planner(False)
    assert verified['checkpoint_sha256']==sha(weights)
    count=request['samples']
    clips=sorted((bank/r['clip'] for r in verified['rows']),key=lambda p:json.loads((p/'generation.json').read_text())['batch_index'])
    hashes={r['clip']:r['sha256'] for r in verified['rows']}
    assert len(clips)==count
    initial,starting=[],[]
    for i,p in enumerate(clips):
        assert sha(p/'motion.npz')==hashes[str(p.relative_to(bank))]
        meta=json.loads((p/'generation.json').read_text())
        assert meta['batch_index']==i and meta['block_prompts']==[request['prompt']]*5
        with np.load(p/'motion.npz') as z:
            initial.append(z['final_step_latents'][:,0])
            starting.append(z['final_step_latents'][:,1])
    def cuda(array):
        return torch.as_tensor(np.asarray(array),device='cuda',dtype=torch.float32)
    zero=cuda(initial)
    start=cuda(starting)
    with np.load(bank/'prefix.npz') as z:
        prefix_native=cuda(z['features']).repeat(count,1,1)
    with np.load(feedback) as z:
        goal,rest,head,neutral=[cuda(z[k]) for k in ('goal','rest','head','neutral')]
        if 'builds' in z:
            builds=['mri-small','mri-baseline','mri-large']
            if 'source_sha256' in z:
                assert z['source_sha256'].item() in hashes.values() and z['stance'].item()==request['prefix_stance']
                selected=z['builds'].tolist()
                if 'development_rig' in z:
                    assert selected==[z['development_rig'].item()] and selected[0] in builds
                else:
                    assert len(selected)>=2 and selected==[b for b in builds if b in selected]
                assert goal.shape==(len(selected),200,20,3)
            else:
                assert z['builds'].tolist()==builds
            np.testing.assert_allclose(z['time_s'],np.arange(200)/20)
            feedback_key='family_reference_sha256'
        else:
            assert sha(feedback)==request['rig_reference_sha256']
            assert z['stance'].item()==request['prefix_stance'] and goal.shape==(200,20,3)
            goal,rest,head=goal[None],rest[None],head[None]
            feedback_key='rig_reference_sha256'
    with torch.no_grad():
        condition=dict(text=[request['prompt']]*count,text_embed=model.encode_text([request['prompt']]*count),
                       scale=torch.full((count,),5.,device='cuda'),
                       mask=torch.ones(count,1,1,args.pred_len,dtype=torch.bool,device='cuda'))
    tick=torch.zeros(count,dtype=torch.long,device='cuda')
    assert model.guidance_type=='text' and model.model.cond_mode=='text'
    def guided(latent,conditions):
        # The sampler deep-copies its condition dictionary. Keep the differentiable
        # prefix in both branches and duplicate only the dictionary for text dropout.
        uncond=dict(conditions,text_uncond=True)
        conditioned=model.model(latent,tick,conditions)
        unconditional=model.model(latent,tick,uncond)
        return unconditional+conditions['scale'].view(-1,1,1,1)*(conditioned-unconditional)
    def decode(latents,with_raw=False):
        prefix=((prefix_native-mean)/std).transpose(1,2).unsqueeze(2)
        blocks=[]
        raw=[]
        for i in range(5):
            conditions=dict(condition,prefix=prefix)
            block=guided(latents[:,i].contiguous(),conditions)
            if with_raw:
                raw.append(model(zero[:,i].contiguous(),tick,y=conditions)[:,:,0].transpose(1,2))
            prefix=block[...,-args.context_len:]
            blocks.append(block[:,:,0].transpose(1,2))
        features=torch.cat(blocks,dim=1)*std+mean
        xyz=recover_from_ric(torch.cat([prefix_native,features],dim=1),22)[:,args.context_len:]
        return features,xyz,raw
    z=torch.nn.Parameter(start.clone())
    optim=torch.optim.Adam([z],lr=.004)
    best_peak=torch.full((count,),float('inf'),device='cuda')
    best_score=best_peak.clone()
    if hold_interval:
        support={'left':0,'right':1}[request['prefix_stance']]
        start_tick,end_tick=[round(t*20) for t in hold_interval]
        if not 0<=start_tick<end_tick<200 or end_tick-start_tick<40:
            raise ValueError('The prescribed hold must span at least two seconds inside the generated clip')
    best=z.detach().clone()
    best_iter=torch.zeros(count,dtype=torch.int64,device='cuda')
    for i in range(updates+1):
        features,xyz,_=decode(z)
        errors=torch.stack([register(xyz,r,neutral,h)-g for r,h,g in zip(rest,head,goal,strict=True)],dim=1)
        sq=errors.square().sum(-1)*1e6
        mm=sq.clamp_min(1e-8).sqrt().flatten(1)
        peaks=mm.amax(dim=1)
        violation=torch.zeros_like(peaks)
        if hold_interval:
            stance=xyz[:,:,[7+support,10+support]][...,[0,2]]
            drift=1000*(stance[:,start_tick:end_tick+1]-stance[:,:1]).norm(dim=-1)
            free=xyz[:,:,[8-support,11-support],1]
            rise=1000*(free-free[:,:1])
            limit=torch.relu(drift-15).flatten(1).amax(dim=1)
            lift=torch.relu(45-rise[:,start_tick:end_tick+1]).flatten(1).amax(dim=1)
            landing=torch.relu(rise[:,-1].abs()-14).amax(dim=1)
            violation=limit+lift+landing
        score=peaks+6*violation
        if i==0:
            for member,clip in enumerate(clips):
                with np.load(clip/'motion.npz') as old:
                    torch.testing.assert_close(xyz[member],cuda(old['positions_y_up']),atol=1e-5,rtol=1e-5)
            starting_mm=peaks.detach().tolist()
        with torch.no_grad():
            improves=score<best_score
            best[improves]=z.detach()[improves]
            best_iter[improves]=i
            best_peak=torch.where(improves,peaks.detach(),best_peak)
            best_score=torch.minimum(best_score,score.detach())
        if i==updates:
            break
        temperature=.10+.65*(1-i/updates)**2
        worst=temperature*torch.logsumexp(mm/temperature,dim=1).mean()
        loss=worst+.04*mm.square().mean().sqrt()+.1*(z-start).square().mean()+6*violation.mean()
        optim.param_groups[0]['lr']=.00002+.00398*(1-i/updates)**2
        optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([z],1000,error_if_nonfinite=True)
        optim.step()
    with torch.no_grad():
        native,xyz,raw=decode(best,True)
        peaks=torch.stack([(1000*(register(xyz,r,neutral,h)-g)).norm(dim=-1).flatten(1).amax(dim=1)
                           for r,h,g in zip(rest,head,goal,strict=True)],dim=1)
        torch.testing.assert_close(peaks.amax(dim=1),best_peak,rtol=1e-4,atol=1e-3)
    run=dict(request)
    if certificate is not None:
        run['feedback_bounds_sha256']=sha(certificate)
    run.update({feedback_key:sha(feedback)},parent_replay_sha256=sha(bank/'model-replay.json'),
             joint_updates=updates,joint_initial_lr=.004,joint_final_lr=.00002)
    if hold_interval:
        run['source_hold_objective']=dict(interval_s=hold_interval,drift_mm=15,rise_mm=45,return_mm=14,weight=6)
    key=hashlib.sha256(json.dumps(run,sort_keys=True).encode()).hexdigest()[:20]
    dest=output/('dip-prompt-'+key)
    dest.mkdir(exist_ok=True,parents=True)
    (dest/'request.json').write_text(json.dumps(run,indent=2)+'\n')
    shutil.copy2(bank/'prefix.npz',dest/'prefix.npz')
    for i,p in enumerate(clips):
        child=dest/p.relative_to(bank)
        child.mkdir(exist_ok=True,parents=True)
        meta=json.loads((p/'generation.json').read_text())
        meta.update(parent_motion_sha256=sha(p/'motion.npz'),joint_updates=updates,**{feedback_key:sha(feedback)},
                    best_joint_update=int(best_iter[i]),joint_refinement_start_peak_mm=starting_mm[i],
                    peak_to_feedback_at_generator_times_mm=peaks[i].tolist())
        with np.load(p/'motion.npz') as old:
            np.savez_compressed(child/'motion.npz',guided_slots=old['guided_slots'],guided_path=old['guided_path'],
                final_step_latents=torch.stack([zero[i],best[i]],dim=1).cpu().numpy(),starting_optimized_latents=starting[i],
                unrefined_blocks=torch.stack([block[i].T[:,None,:] for block in raw]).cpu().numpy(),
                positions_y_up=xyz[i].cpu().numpy(),features=native[i].cpu().numpy())
        (child/'generation.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(dest,starting_mm,peaks.tolist(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bank',type=Path)
    p.add_argument('feedback',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--updates',type=int,default=600)
    p.add_argument('--check-10mm-bounds',type=Path,help='Reject certified incompatible rig trajectories before GPU refinement')
    p.add_argument('--hold-interval',nargs=2,type=float,metavar=('START','END'))
    a=p.parse_args()
    if a.updates<1:
        p.error('Expected at least one update')
    refine(a.bank,a.feedback,a.output,a.updates,a.hold_interval,a.check_10mm_bounds)
