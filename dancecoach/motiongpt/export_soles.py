"""Export compiled sole meshes at the saved free-root MuJoCo states."""
import hashlib
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

default_rig = Path(__file__).resolve().parents[2] / "data/mujoco_step66/actuated_model.xml"
for arg in sys.argv[1:]:
    folder = Path(arg)
    rig = folder / "actuated_model.xml"
    if not rig.exists():
        rig = default_rig
    model = mj.MjModel.from_xml_path(str(rig))
    data = mj.MjData(model)
    assert hashlib.sha256(rig.read_bytes()).hexdigest() == json.loads((folder / "report.json").read_text())["rig_sha256"]
    geoms = [i for i in range(model.ngeom) if model.geom(i).name.startswith("sole_")]
    names = [model.geom(i).name for i in geoms]
    arrays = {}
    for name, geom in zip(names, geoms):
        mesh = model.geom_dataid[geom]
        start = model.mesh_vertadr[mesh]
        arrays[name + "_vertices"] = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
        start = model.mesh_faceadr[mesh]
        arrays[name + "_faces"] = model.mesh_face[start:start + model.mesh_facenum[mesh]]
    with np.load(folder / "motion.npz") as trajectory:
        states = trajectory["realized_qpos"]
        matrices = []
        for state in states:
            data.qpos[:] = state
            mj.mj_kinematics(model, data)
            matrices.append(np.concatenate((data.geom_xmat[geoms].reshape(-1,3,3), data.geom_xpos[geoms,:,None]), axis=2))
        np.savez_compressed(folder / "sole-surfaces.npz", names=names, transforms=matrices,
                            time_s=trajectory["time_s"], **arrays)
