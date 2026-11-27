"""Compare frozen room estimates in the first true camera's axes with no fitted alignment."""
from pathlib import Path
import hashlib
import json

import cv2
import numpy as np

out = Path(__file__).resolve().parent
room = out.parents[1] / 'observer/single_view/moving-sweep/marked-room'
report = {}
for side, folder in [('right', room), ('left', room/'left-trial')]:
    path = out / f'{side}-room.npz'
    labels = json.loads((folder/'camera-and-labels.json').read_text())
    survey = json.loads((folder/'survey.json').read_text())
    with np.load(path) as data:
        ids = data['frame']
        actual = np.array([labels[i-1]['world_from_camera'] for i in ids])
        first = actual[0] @ np.diag([1, -1, -1, 1])
        world_points = data['points_first_camera_m'] @ first[:3,:3].T + first[:3,3]
        points_error = np.linalg.norm(world_points - survey['points'], axis=1)
        centers, angles = [], []
        for truth, cam in zip(actual, data['world_to_camera_rotvec_translation']):
            rotation = cv2.Rodrigues(cam[:3])[0].T
            center = first[:3,:3] @ (-rotation @ cam[3:]) + first[:3,3]
            centers.append(np.linalg.norm(center - truth[:3,3]))
            relative = truth[:3,:3].T @ first[:3,:3] @ rotation @ np.diag([1,-1,-1])
            angles.append(np.degrees(np.linalg.norm(cv2.Rodrigues(relative)[0])))
    report[side] = dict(estimate_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        recovered_frames=len(ids), total_frames=len(labels), mean_camera_center_m=np.mean(centers),
                        max_camera_center_m=np.max(centers), mean_angle_deg=np.mean(angles),
                        max_angle_deg=np.max(angles), landmark_errors_m=points_error.tolist())
    clip = 'held-out-raises/raise-right' if side=='right' else 'candidates/raise-left-261125461'
    trial = out.parents[1]/'motiongpt/standing-set'/clip/'standing-controller-50hz-d450-world-arms2x'
    with np.load(out/f'{side}-session.npz') as session, np.load(trial/'motion.npz') as sim:
        np.testing.assert_array_equal(ids,session['frame'])
        np.testing.assert_allclose(sim['time_s'][ids-1],session['time_s'])
        xyz = session['points_first_camera_m'] @ first[:3,:3].T + first[:3,3]
        truth = sim['positions_y_up'][ids-1][:,[16,17,20,21]][:,:,[0,2,1]].copy()
        truth[:,:,1] *= -1
        j = int(side=='right')
        report[side]['joint_mean_error_m'] = np.linalg.norm(xyz-truth,axis=2).mean(0).tolist()
        report[side]['recovered_raise_peak_m'] = float((xyz[:,2+j,2]-xyz[:,j,2]).max())
        report[side]['actual_raise_peak_m'] = float((truth[:,2+j,2]-truth[:,j,2]).max())
(out/'room-evaluation.json').write_text(json.dumps(report, indent=2)+'\n')
print(report)
