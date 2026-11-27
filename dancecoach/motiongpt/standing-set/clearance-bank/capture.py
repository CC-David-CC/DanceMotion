"""Take twelve evenly spaced synchronized RGB samples per distinct generated performance."""
from pathlib import Path
from dataclasses import asdict
import hashlib
import json
import sys
import subprocess
import os
import numpy as np

here=Path(__file__).resolve().parent
module=here.parents[1]
sys.path.insert(0,str(module))
from cesium_skin import SkinGirth,faces,skin
legacy=module/'ensemble-pilot/skinned-crossing'
template=json.loads((legacy/'anchored/placement/wave/scene.json').read_text())
def capture(folder,trajectory,row,body_scale=1.,camera_shots=None,source_ticks=None, *, girth=SkinGirth(), foot_rig=None, articulated_feet=False):
    if articulated_feet and foot_rig is None:
        raise ValueError("Articulated feet require the realized trajectory's foot rig")
    dst=folder/'capture'
    foot_hash = hashlib.sha256(Path(foot_rig).read_bytes()).hexdigest() if foot_rig is not None else None
    if (dst/'capture.json').exists():
        previous=json.loads((dst/'scene.json').read_text())
        if previous.get('foot_rig_sha256') != foot_hash or previous.get('articulated_feet', False) != articulated_feet:
            raise ValueError('Capture directory already contains a different foot fit')
        if previous.get('skin_girth',asdict(SkinGirth())) != asdict(girth):
            raise ValueError('Capture directory already contains a different skin girth')
        return
    dst.mkdir(exist_ok=True)
    with np.load(trajectory) as f:
        indices=(np.linspace(0,len(f['time_s'])-1,12).round().astype(int)
                 if source_ticks is None else np.asarray(source_ticks, dtype=int))
        xyz=f['positions_y_up'][indices][...,[0,2,1]]*[1,-1,1]
        times=f['time_s'][indices]
        states = f['realized_qpos'][indices] if foot_rig is not None else None
    if foot_rig is not None:
        import mujoco
        from fit_foot_skin import FootSkin
        report = json.loads(Path(trajectory).with_name('report.json').read_text())
        if report['rig_sha256'] != foot_hash:
            raise ValueError('Foot rig does not match the realized trajectory')
        feet = FootSkin(mujoco.MjModel.from_xml_path(str(foot_rig)), articulated=articulated_feet)
        deformations = (feet.pose(q) for q in states)
    else:
        deformations = (None for _ in xyz)
    verts=np.array([[skin(p,body_scale,girth=girth,foot_vertices=foot)] for p,foot in
                    zip(xyz,deformations,strict=True)],dtype=np.float32)
    xyz=xyz[:,None,:,:]
    np.savez_compressed(dst/'mesh.npz',xyz=xyz,vertices=verts,faces=faces)
    shots=[]
    for view in ('front','orbit'):
        shots_for_rig = template['shots'] if camera_shots is None else camera_shots
        shot=next(s for s in shots_for_rig if s['view']==view)
        cam=np.array(shot['K'])@np.array(shot['world_to_camera_cv'])[:3]
        q=xyz@cam[:,:3].T+cam[:,3]
        np.save(dst/(view+'-targets.npy'),q[...,:2]/q[...,2:])
        for tick,origin in enumerate(indices):
            shots.append(dict(shot,tick=tick,source_tick=int(origin),time_s=float(times[tick])))
    cfg=dict(shots=shots,tracks=[dict(id='dancer_001')],materials=template['materials'][:1],source=row,skin_girth=asdict(girth))
    if foot_hash:
        cfg['foot_rig_sha256'] = foot_hash
        cfg['articulated_feet'] = articulated_feet
    (dst/'scene.json').write_text(json.dumps(cfg))
    # Blender's embedded interpreter imports the common renderer through the folder parent.
    common=module.parents[1]/'DanceMotion-Kimodo-Pilot/render_blender.py'
    link=folder/'render_blender.py'
    if not link.exists():
        link.symlink_to(os.path.relpath(common,folder))
    with (dst/'blender.log').open('w') as log:
        subprocess.run(['blender','-b','-t','8','--python-exit-code','1','-P',legacy/'render.py','--',dst],stdout=log,stderr=subprocess.STDOUT,check=True)
    assert len(json.loads((dst/'capture.json').read_text()))==2*len(indices)
    print(folder.name,flush=True)

if __name__=='__main__':
    for row in json.loads((here/'inventory.json').read_text()):
        if not row['duplicate_of']:
            folder=here/f"clearance-{row['seed']}"
            capture(folder,folder/'standing-controller-50hz-d450-world-arms2x/motion.npz',row)
