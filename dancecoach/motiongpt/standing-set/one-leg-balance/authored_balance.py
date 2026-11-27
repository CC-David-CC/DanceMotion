"""Build mirrored 20 Hz balance references and run bilateral 50 Hz controller trials."""
import json
import subprocess
import sys

import mujoco as mj
import numpy as np

from score import digest, here, replay, rig
from screen_archive import measure


def ramp(t):
    u = np.clip(t, 0, 1)
    return u * u * (3 - 2 * u)


def author(stance, *, transfer_only=False, gated=False):
    model = mj.MjModel.from_xml_path(str(rig))
    d = mj.MjData(model)
    for side in ('left', 'right'):
        d.qpos[model.joint('joint_' + side + '_elbow').qposadr] = .22
    mj.mj_forward(model, d)
    names = ('pelvis left_hip right_hip lumbar left_knee right_knee thoracic '
             'left_ankle right_ankle chest left_toe right_toe neck left_shoulder '
             'right_shoulder head left_shoulder right_shoulder left_elbow right_elbow '
             'left_wrist right_wrist').split()
    rest = d.xpos[[model.body('body_'+name).id for name in names]].copy()
    frames = []
    for t in np.arange(241 if gated else 161) / 20:
        shift = ramp(t-0.5) - ramp(t-6)
        lift = ramp(t-1.75) - ramp(t-5)
        pose = rest.copy()
        pose[:, 0] += (-1 if stance == 0 else 1) * (.045 if transfer_only or gated else .11) * shift
        pose[:, 2] -= .025 * shift
        for side in (0, 1):
            hip, knee, ankle, toe = [i+side for i in (1, 4, 7, 10)]
            pose[[ankle, toe]] = rest[[ankle, toe]]
            if side != stance and not transfer_only:
                pose[[ankle, toe], 2] += .085 * lift
            # Two-link IK in the plane containing the ankle and forward knee pole.
            upper = np.linalg.norm(rest[knee]-rest[hip])
            lower = np.linalg.norm(rest[ankle]-rest[knee])
            axis = pose[ankle]-pose[hip]
            length = np.linalg.norm(axis)
            assert abs(upper-lower) <= length <= upper+lower+1e-9
            axis /= length
            along = (upper**2-lower**2+length**2)/(2*length)
            forward = np.array([0., 1., 0.]) - axis[1]*axis
            pose[knee] = (pose[hip] + along*axis +
                          np.sqrt(max(0., upper**2-along**2))*forward/np.linalg.norm(forward))
        frames.append(pose)
    xyz = np.array(frames)[:, :, [0, 2, 1]]
    xyz[:, :, 2] *= -1
    folder = (here.parent/'weight-shifts' if transfer_only else here) / (('load-gated-' if gated else 'authored-') + ['left','right'][stance])
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder/'motion.npz', positions_y_up=xyz)
    return folder, measure(xyz, 20, stance)


def main(fixed_origin=False):
    results = []
    for stance in (0, 1):
        folder, screen = author(stance)
        assert screen['candidate']
        for scale in (.85, 1., 1.15):
            flags = ['--standing-controller', '--standing-target', str(folder/'motion.npz'),
                     '--capture-hz', '50', '--arm-gravity', '--lateral', '--hip-pitch',
                     '--track-weight-shift', '--lateral-damping', '450']
            if fixed_origin:
                flags.append('--fixed-shift-origin')
            if scale != 1:
                flags += ['--body-scale', str(scale), '--size-aware-gains']
            with (folder/f'controller-{scale}{"-fixed" if fixed_origin else ""}.log' ).open('w') as log:
                subprocess.run([sys.executable, str(here.parents[1]/'track_arms.py'), *flags],
                               stdout=log, check=True)
            for report in folder.glob('standing-controller-*/report.json'):
                meta = json.loads(report.read_text())
                if meta['body_scale'] == scale and report.parent.name.endswith('-fixed-origin') == fixed_origin:
                    assert meta['target_sha256'] == digest(folder/'motion.npz')
                    result = replay(report.parent)
                    break
            else:
                raise RuntimeError('Missing controller trial')
            results.append(dict(source='authored two-link IK', scale=scale, screen=screen, physics=result))
    (here/('authored-fixed-origin.json' if fixed_origin else 'authored-scores.json')).write_text(json.dumps(results, indent=2)+'\n')


if __name__ == '__main__':
    main('--fixed-origin' in sys.argv)
