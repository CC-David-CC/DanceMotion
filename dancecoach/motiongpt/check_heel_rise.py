"""Measure foot skin clearance through a prescribed, unpowered heel rise."""
import json
from pathlib import Path

import mujoco
import numpy as np

from cesium_skin import names, skin, weights
from fit_foot_skin import FootSkin

bank = Path(__file__).resolve().parent / "standing-set"
body_names = ("pelvis left_hip right_hip lumbar left_knee right_knee thoracic left_ankle "
              "right_ankle chest left_toe right_toe neck left_shoulder right_shoulder head "
              "left_shoulder right_shoulder left_elbow right_elbow left_wrist right_wrist").split()


def geom_vertices(model, data, geom):
    mesh = model.mesh(model.geom_dataid[geom])
    start = int(mesh.vertadr[0])
    local = model.mesh_vert[start:start + int(mesh.vertnum[0])]
    return local @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]


def measure(scale, arm, articulated):
    rig = bank / "raise-left" / (
        f"standing-controller-50hz-d450-arm-gravity-body{scale}-arm{arm}-scaled-gains-reach-aware-ankles"
    ) / "actuated_model.xml"
    model = mujoco.MjModel.from_xml_path(str(rig))
    data = mujoco.MjData(model)
    feet = FootSkin(model, articulated=articulated)
    bodies = [model.body("body_" + name).id for name in body_names]
    frames = []
    regions = {}
    heel_local = {}
    for tick in range(101):
        angle = 35 * np.sin(np.pi * tick / 100) ** 2
        for side in ("left", "right"):
            data.joint(f"joint_{side}_ankle").qpos[:] = -np.deg2rad(angle)
            data.joint(f"joint_{side}_mtp").qpos[:] = np.deg2rad(angle)
        mujoco.mj_kinematics(model, data)
        soles = {side: [geom_vertices(model, data, model.geom(f"sole_{side}_section_{i:02}").id)
                        for i in range(6)] for side in ("left", "right")}
        floor = min(v[:, 2].min() for sections in soles.values() for v in sections)
        visible = skin(data.xpos[bodies], scale, foot_vertices=feet.pose(data.qpos))
        row = dict(time_s=tick / 50, angle_deg=float(angle))
        for side, label in (("left", "L"), ("right", "R")):
            if tick == 0:
                influence = sum(weights[:, names.index(f"leg_joint_{label}_{i}")] for i in (3, 5))
                members = np.flatnonzero(influence > .95)
                y = visible[members, 1]
                regions[side] = (members[y <= np.quantile(y, .2)], members[y >= np.quantile(y, .8)])
            heel, toe = regions[side]
            ankle = model.body(f"body_{side}_ankle").id
            rotation = data.xmat[ankle].reshape(3, 3)
            if tick == 0:
                heel_local[side] = (visible[heel] - data.xpos[ankle]) @ rotation
            rigid_heel = heel_local[side] @ rotation.T + data.xpos[ankle]
            sections = soles[side]
            row[side] = {key: float(1000 * (z - floor)) for key, z in (
                ("visible_heel_mm", visible[heel, 2].min()), ("visible_toe_mm", visible[toe, 2].min()),
                ("same_heel_rigid_mm", rigid_heel[:, 2].min()),
                ("sole_heel_section_mm", sections[0][:, 2].min()),
                ("sole_toe_section_mm", sections[-1][:, 2].min()))}
        frames.append(row)
    return dict(articulated=articulated, rig=str(rig.relative_to(bank)), frames=frames)


if __name__ == "__main__":
    rows = [measure(scale, arm, mode) for scale, arm in ((.9, 1.05), (1.1, .95)) for mode in (False, True)]
    (bank / "kinematic-heel-rise.json").write_text(json.dumps(rows, indent=2) + "\n")
    for row in rows:
        print(row["rig"], [row["frames"][i]["left"] for i in (0, 50, 100)])
