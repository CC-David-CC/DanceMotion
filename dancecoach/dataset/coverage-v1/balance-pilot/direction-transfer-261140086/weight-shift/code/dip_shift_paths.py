"""Add an anticipatory upper-body translation to the existing directional shoe paths."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from dip_direction_paths import ramp
from dip_guided_balance import read
from omni_replay_guides import digest


def build(control):
    output = control.parent/'weight-shift'
    output.mkdir(exist_ok=True)
    spec = read(control/'protocol.json')
    spec.update(control_protocol_sha256=digest(control/'protocol.json'),
                conditioning='Same four shoe paths plus a horizontal pelvis, chest and head translation toward the stance shoe.',
                guided_slots=[7,8,10,11,0,9,15],transfer_s=[.4,2.1],return_s=[7.6,9.3],
                target='Upper-body displacement equals the horizontal vector from the ankle midpoint to the stance ankle.',
                physical_selection='For each direction take the source candidate with the longest direction hold, breaking ties by batch index. Test on all three matched rigs with the checked starting pose.')
    shutil.copyfile(control/'standing.npz',output/'standing.npz')
    t = np.arange(200)/20
    transfer = ramp((t-.4)/1.7)*(1-ramp((t-7.6)/1.7))
    spec['control_path_sha256']={}
    for name in spec['prompts']:
        path=control/(name+'-feet.npz')
        spec['control_path_sha256'][name]=digest(path)
        with np.load(path) as old:
            targets=old['targets'].copy()
            with np.load(output/'standing.npz') as standing:
                np.testing.assert_array_equal(targets[:,:21],standing['targets'])
            for side in (0,1):
                ankles=targets[side,0,7:9]
                shift=ankles[side]-ankles.mean(axis=0)
                shift[1]=0
                for slot in (0,9,15):
                    targets[side,20:,slot]+=transfer[:,None]*shift
            np.testing.assert_array_equal(targets[:,:,[7,8,10,11]],old['targets'][:,:,[7,8,10,11]])
            np.testing.assert_array_equal(targets[:,:21],old['targets'][:,:21])
            np.savez_compressed(output/(name+'-paths.npz'),targets=targets,prefix_source=old['prefix_source'])
    (output/'protocol.json').write_text(json.dumps(spec,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('control',type=Path)
    build(parser.parse_args().control)
