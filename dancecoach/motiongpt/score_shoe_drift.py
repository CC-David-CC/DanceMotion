"""Measure horizontal displacement of fixed collision-mesh vertices at 50 Hz."""
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

root = Path(__file__).resolve().parent
site = root.parent / 'site/6'


def world_vertices(data, geom, vertices):
    return vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]


def markers(model, data):
    mj.mj_forward(model, data)
    result = []
    for side in ('left', 'right'):
        for label, section in [('heel', '00'), ('toe', '05')]:
            geom = model.geom(f'sole_{side}_section_{section}').id
            mesh = model.geom_dataid[geom]
            start = model.mesh_vertadr[mesh]
            vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
            rest = world_vertices(data, geom, vertices)
            end = rest[:, 1].min() if label == 'heel' else rest[:, 1].max()
            ring = np.flatnonzero(np.isclose(rest[:, 1], end, atol=1e-6))
            lowest = ring[rest[ring, 2].argmin()]
            result.append((side + '_' + label, geom, vertices[lowest]))
    return result


def measure(row):
    path = root / row['trial']
    rig = path / 'actuated_model.xml'
    assert hashlib.sha256(rig.read_bytes()).hexdigest() == row['rig_sha256']
    model = mj.MjModel.from_xml_path(str(rig))
    data = mj.MjData(model)
    points = markers(model, data)
    with np.load(path / 'motion.npz') as archive:
        times = archive['time_s']
        np.testing.assert_allclose(np.diff(times), .02)
        track = []
        for pose in archive['realized_qpos']:
            data.qpos[:] = pose
            mj.mj_kinematics(model, data)
            track.append([world_vertices(data, geom, vertex) for _, geom, vertex in points])
    track = np.asarray(track)
    assert len(track) == len(times) == row['frames'] and np.isfinite(track).all()
    delta = np.linalg.norm(track[:, :, :2] - track[0, :, :2], axis=2) * 1000
    return dict(trial=row['trial'], skill=row['skill'], build=row['build'], passed=row['passed'],
                landmarks={name: dict(peak_mm=float(delta[:, i].max()), final_mm=float(delta[-1, i]),
                                      peak_s=float(times[delta[:, i].argmax()]))
                           for i, (name, _, _) in enumerate(points)})


if __name__ == '__main__':
    rows = json.loads((site / 'proportioned-basics.json').read_text())['trials']
    trials = [measure(row) for row in rows if row['damping'] == 700]
    assert len({(r['skill'], r['build']) for r in trials}) == len(trials) == 10
    (site / 'shoe-drift.json').write_text(json.dumps(dict(
        method='Horizontal distance from first saved pose at 50 Hz for a fixed vertex at each end of the collision shoe, including unloaded frames.',
        trials=trials), indent=2) + '\n')
    for r in trials:
        print(r['skill'], r['build'], r['passed'], round(max(m['peak_mm'] for m in r['landmarks'].values()), 1))
