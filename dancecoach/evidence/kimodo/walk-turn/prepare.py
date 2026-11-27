"""Prepare the official packaged two-prompt SOMA30 example for native pilot capture."""
import json
from pathlib import Path
import sys

import numpy as np

here=Path(__file__).resolve().parent
pilot=here.parents[3]/'DanceMotion-Kimodo-Pilot'
sys.path.insert(0,str(pilot))
from dm_common import json_write, prepare_scenes, sha256
from export_mujoco import export_scene

digest=sha256(here/'motion.npz')
assert digest=='7c7731d7e84fb0944fb23a71bff2086e766f2f7884bd26e1b1ce36710ff84537'
skeleton_path=here.parents[1]/'page6/run-leap/skeleton.json'
skeleton=json.loads(skeleton_path.read_text())
with np.load(here/'motion.npz') as a:
    data=dict(a)
rot=data['global_rot_mats'].astype(float)
local=rot.copy()
for j,p in enumerate(skeleton['parents']):
    if p>=0:local[:,j]=rot[:,p].transpose(0,2,1)@rot[:,j]
np.savez_compressed(here/'derived.npz',**data,local_rot_mats=local,root_positions=data['posed_joints'][:,0])
meta=json.loads((here/'meta.json').read_text())
config=dict(source_fps=30,duration_s=len(rot)/30,width=480,height=360,fov_y_degrees=50,
            capture_times_s=[0,2,106/30,4.5,6,226/30],families=[dict(id='walk_turn',seeds=[meta['seed']])],
            dancer_counts=[1],source_motion_kind='official packaged Kimodo SOMA30 example, local rotations derived from global rotations')
index=dict(skeleton_path=str(skeleton_path.relative_to(here.parents[1])),sources=[
    dict(id='upstream_02',person_id='dancer_001',family_id='walk_turn',num_frames=len(rot),fps=30,
         path='derived.npz',sha256=sha256(here/'derived.npz'))],foot_contact_names=['LeftFoot','LeftToeBase','RightFoot','RightToeBase'])
index['skeleton_path']='../../'+index['skeleton_path']
scene_index=prepare_scenes(config,index,here)
entry=scene_index['scenes'][0]
folder=here/entry['path']
scene=json.loads((folder/'scene.json').read_text())
scene['render_samples']=8
json_write(folder/'scene.json',scene)
entry['input_sha256']['scene.json']=sha256(folder/'scene.json')
json_write(here/'scene_index.json',scene_index)
with np.load(folder/'motion.npz') as raw:
    report=export_scene(scene,json.loads((folder/'skeleton.json').read_text()),dict(raw),folder/'mujoco')
json_write(here/'native-check.json',report)
json_write(here/'provenance.json',dict(example='02_multi_text_prompt',native_archive_sha256=digest,
    upstream_meta_sha256=sha256(here/'meta.json'),skeleton_sha256=sha256(skeleton_path),derived_sha256=sha256(here/'derived.npz'),config=config))
