"""Build four foot-marker task paths from a standing prefix for the matched direction experiment."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from dip_guided_balance import read
from omni_replay_guides import digest


def ramp(value):
    u=np.clip(value,0,1)
    return u**3*(10-15*u+6*u*u)


def make(parent):
    result=parent/'foot-paths'
    result.mkdir(exist_ok=True)
    spec=read(parent/'protocol.json')
    spec.update(conditioning='Four prescribed ankle/toe paths. Frozen text-conditioned model. No measured future performance.',
                latent_updates_per_block=600,guided_slots=[7,8,10,11],
                horizontal_leg_lengths=.22,vertical_leg_lengths=.16,lift_s=[2.2,3.4],lower_s=[6.2,7.6],
                control_protocol_sha256=digest(parent/'protocol.json'))
    (result/'protocol.json').write_text(json.dumps(spec,indent=2)+'\n')
    shutil.copyfile(parent/'standing.npz',result/'standing.npz')
    with np.load(parent/'standing.npz') as z:
        prefix=z['targets']
    assert prefix.shape==(2,21,22,3)
    times=np.arange(200)/20
    up,down=spec['lift_s'],spec['lower_s']
    envelope=ramp((times-up[0])/(up[1]-up[0]))*(1-ramp((times-down[0])/(down[1]-down[0])))
    for action in spec['prompts']:
        targets=np.repeat(prefix[:,:1],220,axis=1)
        for side in (0,1):
            swing=1-side
            pose=prefix[side,0]
            outward=pose[1+swing]-pose[1+side]
            outward[1]=0
            outward/=np.linalg.norm(outward)
            forward=(pose[10:12]-pose[7:9]).mean(axis=0)
            forward[1]=0
            forward-=outward*(forward@outward)
            forward/=np.linalg.norm(forward)
            leg=np.linalg.norm(pose[7+swing]-pose[4+swing])+np.linalg.norm(pose[4+swing]-pose[1+swing])
            delta=spec['horizontal_leg_lengths']*(outward if action=='outward' else forward)
            delta[1]=spec['vertical_leg_lengths']
            for j in (7+swing,10+swing):
                targets[side,20:,j]+=leg*envelope[:,None]*delta
        targets[:,:21]=prefix
        np.savez_compressed(result/(action+'-feet.npz'),targets=targets,prefix_source='Identical measured 21-pose starting prefix')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('control',type=Path)
    make(p.parse_args().control)
