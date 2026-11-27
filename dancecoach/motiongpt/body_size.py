"""Scale the Step 66 physical mannequin and score bilateral reaches in arm lengths."""
import xml.etree.ElementTree as ET

import numpy as np


def scaled_rig(path, scale, arm_ratio, thigh_ratio=1., shin_ratio=1., torso_ratio=1., *, arm_radius_ratio=None):
    """Keep material density constant and derive mass and inertia from resized solids."""
    if arm_radius_ratio is None:
        arm_radius_ratio = arm_ratio
    tree = ET.parse(path)
    tree.find("compiler").attrib.pop("settotalmass")
    root = tree.find("worldbody/body")
    arm_parts = set()
    for side in ("left", "right"):
        shoulder = root.find(f".//body[@name='body_{side}_shoulder']")
        arm_parts.update(shoulder.iter())
        arm_parts.remove(shoulder)  # Shoulder attachment belongs to the torso.
    for element in root.iter():
        factor = scale * (arm_ratio if element in arm_parts else 1)
        for key in ("pos", "fromto", "size"):
            if key in element.attrib:
                dimension = scale * arm_radius_ratio if key == "size" and element in arm_parts else factor
                element.set(key, " ".join(str(float(x) * dimension) for x in element.get(key).split()))
    # Stretch each selected link along its length. Move its distal joint and
    # collision capsule together, leaving neighboring segment lengths intact.
    links = [(f'{side}_{joint}', f'{side}_{child}', ratio)
             for side in ('left', 'right')
             for joint, child, ratio in [('hip', 'knee', thigh_ratio), ('knee', 'ankle', shin_ratio)]]
    links.extend((a, b, torso_ratio) for a, b in
                 [('pelvis', 'lumbar'), ('lumbar', 'thoracic'), ('thoracic', 'chest')])
    pelvis_z_change = 0.
    for parent, child, ratio in links:
        if ratio == 1.:
            continue
        distal = root.find(f".//body[@name='body_{child}']")
        offset = np.fromstring(distal.get('pos'), sep=' ')
        capsule = root.find(f".//geom[@name='surface_{parent}_to_{child}']")
        endpoints = np.fromstring(capsule.get('fromto'), sep=' ').reshape(2, 3)
        endpoints[1] += offset * (ratio - 1)
        capsule.set('fromto', ' '.join(map(str, endpoints.ravel())))
        distal.set('pos', ' '.join(map(str, offset * ratio)))
        if parent in ('left_hip', 'left_knee'):
            pelvis_z_change -= offset[2] * (ratio - 1)
    if pelvis_z_change:
        pos = np.fromstring(root.get('pos'), sep=' ')
        pos[2] += pelvis_z_change
        root.set('pos', ' '.join(map(str, pos)))
    for mesh in tree.findall("asset/mesh"):
        mesh.set("scale", " ".join([str(scale)] * 3))
    return tree


def _limb_tracking(source, realized, source_times, sample_times, chain):
    """Retarget each source segment direction to its corresponding realized length."""
    proximal, middle, distal = (slice(i, i + 2) for i in chain)
    lateral = source[0, 2] - source[0, 1]
    lateral[1] = 0
    lateral /= np.linalg.norm(lateral)
    up = np.array([0., 1., 0.])
    basis = np.stack([lateral, up, np.cross(lateral, up)])
    valid = sample_times <= source_times[-1]
    source = np.stack([np.interp(sample_times[valid], source_times, c)
                       for c in source.reshape(len(source), -1).T], axis=-1).reshape(-1, 22, 3) @ basis.T
    realized = realized[valid]
    upper = realized[:, middle] - realized[:, proximal]
    lower = realized[:, distal] - realized[:, middle]
    lengths = np.stack([np.linalg.norm(v, axis=-1).mean(0) for v in (upper, lower)])
    target = np.zeros_like(upper)
    for idx, (start, end) in enumerate(((proximal, middle), (middle, distal))):
        bone = source[:, end] - source[:, start]
        norm = np.linalg.norm(bone, axis=-1, keepdims=True)
        if np.any(norm < 1e-8):
            raise ValueError("Source limb segment has zero length")
        target += bone / norm * lengths[idx, :, None]
    error = np.linalg.norm(upper + lower - target, axis=-1).mean(0)
    return lengths, error


def target_leg_metrics(source, realized, source_times, sample_times):
    """Compare hip-relative ankles in the initial facing frame, preserving later turns."""
    lengths, error = _limb_tracking(source, realized, source_times, sample_times, (1, 4, 7))
    return dict(thigh_length_m=lengths[0].tolist(), shin_length_m=lengths[1].tolist(),
                mean_ankle_error_m=error.tolist(),
                mean_ankle_error_leg_lengths=(error / lengths.sum(0)).tolist(), sides=["left", "right"])


def target_reach_metrics(source, realized, source_times, sample_times):
    """Compare shoulder-relative wrists in each arm's units using realized segment lengths."""
    lengths, error = _limb_tracking(source, realized, source_times, sample_times, (16, 18, 20))
    return dict(arm_length_m=lengths.sum(0).tolist(), mean_wrist_error_m=error.tolist(),
                mean_wrist_error_arm_lengths=(error / lengths.sum(0)).tolist(), sides=["left", "right"])


def baseline_equivalent_pose(pose, scale, arm_ratio):
    """Express body travel and shoulder-relative arm reach in baseline-rig units."""
    equivalent = pose / scale
    for point in (18, 19, 20, 21):
        shoulder = 16 + point % 2
        equivalent[:, point] = equivalent[:, shoulder] + (pose[:, point] - pose[:, shoulder]) / (scale * arm_ratio)
    return equivalent
