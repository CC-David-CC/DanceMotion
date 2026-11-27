"""Check matched forward and sideways lift prompts using the registered standing axes."""
import argparse
import json
from pathlib import Path

import numpy as np

from dip_guided_balance import read
from omni_alignment import HERE
from omni_replay_guides import digest


def direction(xz,side,leg):
    free=1-side
    hips=xz[0,1+free]-xz[0,1+side]
    outward=hips/np.linalg.norm(hips)
    toes=(xz[0,10:12]-xz[0,7:9]).mean(axis=0)
    toes-=outward*(toes@outward)
    if np.linalg.norm(toes)<.02:
        raise ValueError('Standing toes do not establish a forward axis')
    forward=toes/np.linalg.norm(toes)
    relative=xz[:,7+free]-xz[:,7+side]
    displacement=(relative-relative[:1])/leg
    return dict(forward=displacement@forward,outward=displacement@outward)

def score(axes,name,t,within,protocol):
    cross=axes['outward' if name=='forward' else 'forward']
    wanted=axes[name]
    ok=within&(wanted>=protocol['direction_min_leg_lengths'])&(wanted>=protocol['direction_dominance_ratio']*abs(cross))
    edges=np.flatnonzero(np.diff(np.r_[False,ok,False])).reshape(-1,2)
    a,b=max(edges,key=lambda pair:pair[1]-pair[0]) if len(edges) else (0,0)
    span=[float(t[a]),float(t[b-1])] if b>a else None
    return (span[1]-span[0] if span else 0.),span


def source_direction(positions,fps,name,row,protocol):
    t=np.arange(len(positions))/fps
    axes=direction(positions[:,:,[0,2]],int(protocol['support']=='right'),row['normalized']['free_leg_m'])
    within=np.ones(len(t),dtype=bool)
    for gate in (row['absolute'],row['normalized']):
        span=gate['hold']['interval_s']
        if span is None:
            within[:]=False
        else:
            within&=(t>=span[0])&(t<=span[1])
    duration,span=score(axes,name,t,within,protocol)
    return axes,duration,span


def summarize(folder):
    protocol=read(folder/'protocol.json')
    result=[]
    for name,prompt in protocol['prompts'].items():
        bank,=(folder/name).glob('dip-prompt-*')
        request=read(bank/'request.json')
        assert request['prompt']==prompt
        sparse='guided_slots' in protocol
        if sparse:
            shifted=bool(request.get('weight_shift'))
            slots=[7,8,10,11,0,9,15] if shifted else [7,8,10,11]
            assert request.get('feet_only') or shifted
            assert request['guided_slots']==protocol['guided_slots']==slots
            path=folder/(name+('-paths.npz' if shifted else '-feet.npz'))
            assert request['steps']==protocol['latent_updates_per_block']
            assert digest(path)==request['guide_sha256']
            if shifted:
                control=folder.parent/'foot-paths'/(name+'-feet.npz')
                assert digest(control)==protocol['control_path_sha256'][name]
                with np.load(control) as old,np.load(path) as new:
                    np.testing.assert_array_equal(new['targets'][:,:,[7,8,10,11]],old['targets'][:,:,[7,8,10,11]])
        else:
            assert request['prefix_only'] and request['steps']==0
        assert request['seed']==protocol['seed'] and request['samples']==protocol['samples_per_prompt']
        with np.load(folder/'standing.npz') as z:
            assert z['targets'].shape[1]==21
            if sparse:
                with np.load(path) as guide:
                    np.testing.assert_array_equal(guide['targets'][:,:21],z['targets'])
            else:
                assert digest(folder/'standing.npz')==request['guide_sha256']
        replay=read(bank/'model-replay.json')
        hashes={str((bank/r['clip']).relative_to(HERE)):r['sha256'] for r in replay['rows']}
        assert len(hashes)==request['samples'] and replay['blocks']==5*len(hashes)
        for row in read(bank/'screen.json')['rows']:
            src=HERE/row['path']
            assert digest(src/'motion.npz')==hashes[row['path']]==row['absolute']['sha256']
            generation=read(src/'generation.json')
            with np.load(src/'motion.npz') as z:
                if sparse:
                    np.testing.assert_array_equal(z['guided_slots'],protocol['guided_slots'])
                else:
                    assert 'guided_path' not in z and np.array_equal(z['final_step_latents'][:,0],z['final_step_latents'][:,1])
                positions=z['positions_y_up']
            axes,duration,span=source_direction(positions,generation['fps'],name,row,protocol)
            result.append(dict(direction=name,slot=generation['batch_index'],source=row['path'],source_sha256=hashes[row['path']],
                               source_screens_pass=row['passes_both'],raw_axis_peak_leg_lengths={k:float(v.max()) for k,v in axes.items()},
                               joint_direction_hold_s=duration,interval_s=span,
                               candidate=bool(row['passes_both'] and duration+1e-10>=protocol['min_direction_hold_seconds'])))
    output=dict(protocol_sha256=digest(folder/'protocol.json'),rows=result)
    (folder/'direction-screens.json').write_text(json.dumps(output,indent=2)+'\n')
    print([(name,sum(r['source_screens_pass'] for r in result if r['direction']==name),
            sum(r['candidate'] for r in result if r['direction']==name)) for name in protocol['prompts']])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    summarize(p.parse_args().folder.resolve())
