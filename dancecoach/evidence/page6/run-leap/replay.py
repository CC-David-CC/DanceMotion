"""Export the packaged SOMA30 example, preserving source positions for FK checks."""
import json
import sys
from pathlib import Path
import numpy as np
folder = Path(__file__).resolve().parent
sys.path.insert(0, str(folder.parents[3]/'DanceMotion-Kimodo-Pilot'))
from dm_common import C, geometry_for
from export_mujoco import export_scene

skeleton = json.loads((folder/'skeleton.json').read_text())
skeleton['neutral_joints'] = (np.asarray(skeleton['neutral_joints']) @ C.T).tolist()
skeleton['geometry'] = geometry_for(skeleton)
source = np.load(folder/'motion.npz')
positions = source['posed_joints'].astype(float) @ C.T
rotations = C @ source['global_rot_mats'].astype(float) @ C.T
local = rotations.copy()
for joint, parent in enumerate(skeleton['parents']):
    if joint != skeleton['root_idx']:
        local[:, joint] = rotations[:, parent].transpose(0,2,1) @ rotations[:, joint]
scene = dict(fps=30, instances=[dict(person_id='dancer_001')],
             foot_contact_names=['LeftFoot','LeftToeBase','RightFoot','RightToeBase'])
motion = dict(timestamps_s=np.arange(len(local))/30, joint_positions_world=positions[:,None],
              local_rot_mats=local[:,None], root_positions=positions[:,None,skeleton['root_idx']],
              foot_contacts=source['foot_contacts'][:,None])
report = export_scene(scene, skeleton, motion, folder)
for key in ('model_file','reference_file'):
    report[key] = Path(report[key]).name
(folder/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
