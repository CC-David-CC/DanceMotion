"""Render a matched camera-clock replay of the same sideways target and both physical plans."""
import argparse
from pathlib import Path
import subprocess
import sys

import mujoco as mj
import numpy as np

from dip_guided_balance import read
from omni_alignment import HERE
from omni_replay_guides import digest
from world_reference import calibrated_head, reference, sample


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    folder=parser.parse_args().folder.resolve()
    after,=[r for r in read(folder/'swing-roll-results.json')['rows'] if r['direction']=='outward' and r['build']=='mri-baseline']
    before,=[r for r in read(folder/'comparison-results.json')['rows'] if r.get('native',{}).get('native_trajectory_sha256')==after['control_native_sha256']]
    assert before['source_sha256']==after['source_sha256'] and before['start_native_sha256']==after['start_native_sha256']
    paths=[]
    for row in (before,after):
        n=row['native']
        path=HERE/n['trial']
        assert digest(path/'native-poses.npz')==n['native_trajectory_sha256']
        info=read(path/'report.json')
        model=mj.MjModel.from_xml_path(str(Path(info['rig'])/'actuated_model.xml'))
        source=HERE/row['source']
        with np.load(source/'motion.npz') as raw:
            keys,xyz=reference(model,raw['positions_y_up'],read(source/'generation.json')['fps'])
        xyz[:,13]=calibrated_head(model,xyz,info['head_calibration_chest_local'])
        xyz[:,:,2]+=info['installation_vertical_shift_m']
        with np.load(path/'trajectory.npz') as z:
            np.testing.assert_allclose(z['expected'],sample(keys,xyz,z['time_s']),rtol=0,atol=1e-8)
        paths.append(path)
    subprocess.run([sys.executable,str(HERE/'omni_alignment_preview.py'),'--whole-trials',*map(str,paths),'--labels',
                    'Swing shoe held flat','Swing shoe allowed to roll','--fps','50','--output',str(folder/'sideways-shoe-roll.mp4')],check=True)
