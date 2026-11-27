"""Re-render the two oblique views using ankle and toe transforms from the saved rollout."""
import json,os,subprocess,sys
from pathlib import Path
import mujoco
import numpy as np
bank=Path(__file__).resolve().parent
sys.path.insert(0,str(bank.parents[1]))
from cesium_skin import skin
from fit_foot_skin import FootSkin
root=bank/'corrected-feet'
dest=root/'capture'
dest.mkdir(parents=True,exist_ok=True)
a,b=[bank/d/'left-raise/capture' for d in ('camera-test','camera-test-rotated')]
scene=json.loads((a/'scene.json').read_text())
shots=[]
for layout,alias in ((a,'front'),(b,'orbit')):
    source=json.loads((layout/'scene.json').read_text())
    shots.extend(dict(s,view=alias) for s in source['shots'] if s['view']=='orbit')
    np.save(dest/(alias+'-targets.npy'),np.load(layout/'orbit-targets.npy'))
scene['shots']=shots
(dest/'scene.json').write_text(json.dumps(scene))
folder,=(bank/'raise-left-261126202').glob('*reach-taper*')
model=mujoco.MjModel.from_xml_path(str(folder/'actuated_model.xml'))
feet=FootSkin(model)
with np.load(folder/'motion.npz') as f:
    states=f['realized_qpos'][[s['source_tick'] for s in shots if s['view']=='front']]
with np.load(a/'mesh.npz') as f:
    xyz,faces,old=f['xyz'],f['faces'],f['vertices']
verts=np.array([[skin(p[0],.97,foot_vertices=feet.pose(q))] for p,q in zip(xyz,states,strict=True)],dtype=np.float32)
np.savez_compressed(dest/'mesh.npz',xyz=xyz,faces=faces,vertices=verts)
report=dict(original_min_z_m=[float(x) for x in old[...,2].min(axis=(1,2))],
            corrected_min_z_m=[float(x) for x in verts[...,2].min(axis=(1,2))])
(root/'foot-check.json').write_text(json.dumps(report,indent=2))
link=root/'render_blender.py'
if not link.exists():link.symlink_to(os.path.relpath((a.parent/'render_blender.py').resolve(),root))
render=bank.parents[1]/'ensemble-pilot/skinned-crossing/render.py'
with (dest/'render.log').open('w') as log:
    subprocess.run(['blender','-b','-t','8','--python-exit-code','1','-P',render,'--',dest],stdout=log,stderr=subprocess.STDOUT,check=True)
