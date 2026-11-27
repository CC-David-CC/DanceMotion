"""Shared motion conventions for the DanceMotion Kimodo pilot.

Native Kimodo data are preserved. Derived scene data are metres, Z-up,
+X-forward, with parent-relative active rotation matrices.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np

C = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
COLORS = [
    [0.13, 0.55, 0.76, 1.], [0.94, 0.44, 0.22, 1.],
    [0.38, 0.71, 0.38, 1.], [0.66, 0.43, 0.77, 1.],
    [0.94, 0.70, 0.23, 1.], [0.19, 0.72, 0.69, 1.],
    [0.85, 0.38, 0.59, 1.], [0.42, 0.54, 0.86, 1.],
    [0.67, 0.64, 0.39, 1.], [0.64, 0.74, 0.80, 1.],
]


def json_read(path):
    return json.loads(Path(path).read_text())


def json_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def config_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def validate_skeleton(skeleton):
    names = skeleton['names']
    parents = np.asarray(skeleton['parents'], dtype=int)
    rest = np.asarray(skeleton['neutral_joints'], dtype=float)
    root = int(skeleton['root_idx'])
    if len(set(names)) != len(names) or rest.shape != (len(names), 3):
        raise ValueError('Skeleton names or rest positions are invalid')
    if not np.isfinite(rest).all() or parents.shape != (len(names),):
        raise ValueError('Skeleton contains nonfinite or malformed arrays')
    if np.where(parents == -1)[0].tolist() != [root]:
        raise ValueError('Expected exactly one declared root')
    if root != 0 or any(p >= j or p < 0 for j, p in enumerate(parents) if j != root):
        raise ValueError('Expected native topologically ordered SOMA hierarchy with root first')


def forward_kinematics(local, roots, skeleton):
    """Independent array FK, supporting arbitrary leading frame/person axes."""
    validate_skeleton(skeleton)
    local = np.asarray(local, dtype=np.float64)
    roots = np.asarray(roots, dtype=np.float64)
    rest = np.asarray(skeleton['neutral_joints'], dtype=float)
    parents = skeleton['parents']
    if local.shape[-3:] != (len(parents), 3, 3) or roots.shape != local.shape[:-3] + (3,):
        raise ValueError('Motion shape does not match the declared skeleton')
    pos = np.zeros(local.shape[:-2] + (3,), dtype=float)
    rot = np.zeros_like(local)
    for j, p in enumerate(parents):
        if p == -1:
            pos[..., j, :] = roots
            rot[..., j, :, :] = local[..., j, :, :]
        else:
            rot[..., j, :, :] = rot[..., p, :, :] @ local[..., j, :, :]
            pos[..., j, :] = pos[..., p, :] + np.einsum('...ij,j->...i', rot[..., p, :, :], rest[j] - rest[p])
    return pos, rot


def geometry_for(skeleton):
    """One local-coordinate proxy definition shared by Blender and MuJoCo.

    These are illustrative capsule/sphere bodies, not a fitted SOMA skin or
    the historical DanceMotion 32-landmark mechanical mannequin.
    """
    rest = np.asarray(skeleton['neutral_joints'], dtype=float)
    geoms = []
    for j, parent in enumerate(skeleton['parents']):
        if parent < 0:
            continue
        offset = rest[j] - rest[parent]
        if np.linalg.norm(offset) < 1e-7:
            continue
        name = skeleton['names'][j]
        key = name.lower()
        if any(s in key for s in ['thumb', 'index', 'middle', 'ring', 'pinky']):
            radius = .009
        elif 'upleg' in key:
            radius = .065
        elif 'leg' in key:
            radius = .065
        elif any(s in key for s in ['toe', 'foot']):
            radius = .035
        elif 'forearm' in key or 'hand' in key:
            radius = .038
        elif 'arm' in key or 'shoulder' in key:
            radius = .05
        elif 'spine' in key or 'neck' in key:
            radius = .085
        else:
            radius = .028
        geoms.append({'name': f'bone_{j:03d}', 'body_index': parent, 'type': 'capsule',
                      'fromto': [0., 0., 0., *offset.tolist()], 'size': [radius]})
    geoms.append({'name': 'pelvis_volume', 'body_index': skeleton['root_idx'],
                  'type': 'sphere', 'pos': [0., 0., 0.], 'size': [.115]})
    if 'Head' in skeleton['names']:
        geoms.append({'name': 'head_volume', 'body_index': skeleton['names'].index('Head'),
                      'type': 'sphere', 'pos': [0., 0., .065], 'size': [.10]})
    return geoms


def load_native(path, skeleton, expected_frames):
    with np.load(path, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    for name in ['posed_joints', 'local_rot_mats', 'global_rot_mats', 'root_positions', 'foot_contacts']:
        if name not in arrays or not np.isfinite(arrays[name]).all():
            raise ValueError(f'Missing or nonfinite native motion array: {name}')
    if arrays['local_rot_mats'].shape[0] != expected_frames:
        raise ValueError('Unexpected source frame count')
    local = np.asarray(arrays['local_rot_mats'], dtype=float)
    ortho = np.max(np.abs(local @ np.swapaxes(local, -1, -2) - np.eye(3)))
    if ortho > 2e-4 or np.max(np.abs(np.linalg.det(local) - 1)) > 2e-4:
        raise ValueError('Local rotations are not proper rotation matrices')
    pos, glob = forward_kinematics(local, arrays['root_positions'], skeleton)
    position_error = float(np.max(np.linalg.norm(pos - arrays['posed_joints'], axis=-1)))
    rotation_error = float(np.max(np.abs(glob - arrays['global_rot_mats'])))
    if position_error > 2e-4 or rotation_error > 2e-4:
        raise ValueError(f'Native FK disagrees with output: {position_error:.6g} m, rotation {rotation_error:.6g}')
    return arrays, {'native_fk_max_error_m': position_error, 'native_rotation_max_error': rotation_error}


def canonical_motion(native, skeleton):
    """One derived scene state from root translations and proper local rotations.

    Native float arrays remain untouched in sources/. The nearest SO(3)
    projection removes matrix roundoff at the representation boundary; all
    derived positions and global orientations then come from this one FK.
    """
    raw = np.asarray(native['local_rot_mats'], dtype=float)
    u, _, vh = np.linalg.svd(raw)
    correction = np.ones(raw.shape[:-2] + (3,))
    correction[..., -1] = np.linalg.det(u @ vh)
    local = (u * correction[..., None, :]) @ vh
    pos, glob = forward_kinematics(local, native['root_positions'], skeleton)
    changes = {'local_rotation_roundoff_max_abs': float(np.max(np.abs(local - raw))),
               'canonical_fk_vs_native_positions_max_m': float(np.max(np.linalg.norm(pos - native['posed_joints'], axis=-1))),
               'canonical_global_vs_native_max_abs': float(np.max(np.abs(glob - native['global_rot_mats'])))}
    if max(changes.values()) > 2e-4:
        raise ValueError('Canonical FK exceeds the native consistency tolerance: ' + str(changes))
    return {**native, 'local_rot_mats': local, 'posed_joints': pos, 'global_rot_mats': glob}, changes


def prepare_scenes(config, source_index, out):
    out = Path(out)
    native = json_read(out / source_index['skeleton_path'])
    validate_skeleton(native)
    skeleton = dict(native)
    skeleton['coordinate_system'] = 'right-handed Z-up, +X-forward; metres'
    skeleton['native_to_world_rotation'] = C.tolist()
    skeleton['neutral_joints'] = (np.asarray(native['neutral_joints']) @ C.T).tolist()
    skeleton['geometry'] = geometry_for(skeleton)
    skeleton['geometry_scope'] = 'Capsule/sphere visualization proxy; no fitted skin or biomechanical validation'
    fps = float(config['source_fps'])
    frames = round(config['duration_s'] * fps)
    timestamps = np.arange(frames, dtype=float) / fps
    native_data = {}
    checks = {}
    for source in source_index['sources']:
        if source['fps'] != fps or source['num_frames'] != frames:
            raise ValueError('All source clips must share the declared native clock')
        if sha256(out / source['path']) != source['sha256']:
            raise ValueError('Source checksum mismatch: ' + source['id'])
        data, checks[source['id']] = load_native(out / source['path'], native, frames)
        native_data[source['id']], canonical_checks = canonical_motion(data, native)
        checks[source['id']].update(canonical_checks)
    all_local_xy = np.concatenate([d['posed_joints'].reshape(-1, 3) @ C.T for d in native_data.values()])[:, :2]
    # One shared master spacing is derived from ALL source trajectories. No
    # condition-specific scaling, heading, time wrapping, or recentering occurs.
    radius = float(np.max(np.linalg.norm(all_local_xy, axis=1))) + .15
    spacing = max(2.6, 2.0 * radius + .30)
    slots = np.array([[0, 0], [0, 1], [1, 0], [0, -1], [-1, 0],
                      [1, 1], [1, -1], [-1, 1], [-1, -1], [2, 0]], dtype=float) * spacing
    master = []
    for i, xy in enumerate(slots):
        master.append({'person_id': f'dancer_{i+1:03d}', 'translation_m': [*xy.tolist(), 0.],
                       'yaw_rad': 0., 'color': COLORS[i]})
    bound_parts = []
    for source in source_index['sources']:
        i = int(source['person_id'].split('_')[-1]) - 1
        bound_parts.append(native_data[source['id']]['posed_joints'].reshape(-1, 3) @ C.T + np.array(master[i]['translation_m']))
    bounds = np.concatenate(bound_parts)
    lower, upper = bounds.min(axis=0) - .18, bounds.max(axis=0) + .18
    target = (lower + upper) / 2
    target[2] = max(.8, target[2])
    horizontal_radius = float(np.max(np.linalg.norm(bounds[:, :2] - target[:2], axis=1))) + .5
    camera_radius = max(8., horizontal_radius / np.sin(np.deg2rad(config['fov_y_degrees'] / 2)) + 1.)
    height = max(3., .22 * camera_radius)
    fixed = []
    for name, angle in [('fixed_NE', 45), ('fixed_NW', 135), ('fixed_SW', 225), ('fixed_SE', 315)]:
        a = np.deg2rad(angle)
        fixed.append({'id': name, 'position': [float(target[0]+camera_radius*np.cos(a)),
                       float(target[1]+camera_radius*np.sin(a)), height]})
    cameras = {'target': target.tolist(), 'fixed': fixed,
               'moving': {'id': 'moving', 'center': target[:2].tolist(), 'radius': camera_radius,
                          'z': height, 'start_angle_rad': -np.pi/8, 'end_angle_rad': np.pi/8},
               'fov_y_degrees': config['fov_y_degrees'], 'clip_start': .05, 'clip_end': 200.}
    capture_indices = [int(round(t * fps)) for t in config['capture_times_s']]
    if len(set(capture_indices)) != len(capture_indices) or any(i < 0 or i >= frames for i in capture_indices):
        raise ValueError('Capture times do not select unique existing frames')
    scenes = []
    for family in config['families']:
        by_person = {s['person_id']: s for s in source_index['sources'] if s['family_id'] == family['id']}
        for count in config['dancer_counts']:
            instances = []
            motion = {k: [] for k in ['joint_positions_world', 'local_rot_mats', 'global_rot_mats', 'root_positions', 'foot_contacts']}
            for master_person in master[:count]:
                source = by_person[master_person['person_id']]
                data = native_data[source['id']]
                translation = np.asarray(master_person['translation_m'])
                motion['joint_positions_world'].append(np.asarray(data['posed_joints']) @ C.T + translation)
                motion['root_positions'].append(np.asarray(data['root_positions']) @ C.T + translation)
                for key in ['local_rot_mats', 'global_rot_mats']:
                    motion[key].append(C @ np.asarray(data[key]) @ C.T)
                motion['foot_contacts'].append(np.asarray(data['foot_contacts']))
                instances.append({**master_person, 'source_id': source['id'], 'source_path': source['path'],
                                  'source_sha256': source['sha256'], 'source_time_offset_s': 0.})
            arrays = {k: np.stack(v, axis=1) for k, v in motion.items()}
            arrays['timestamps_s'] = timestamps
            scene_id = f"{family['id']}_n{count:02d}"
            folder = out / 'scenes' / scene_id
            folder.mkdir(parents=True, exist_ok=True)
            scene = {'schema': 'dancemotion.kimodo.scene.v1', 'id': scene_id, 'family_id': family['id'],
                     'source_group_id': family['id'], 'dancer_count': count, 'fps': fps, 'num_frames': frames,
                     'duration_s': config['duration_s'], 'instances': instances, 'cameras': cameras,
                     'width': config['width'], 'height': config['height'], 'capture_indices': capture_indices,
                     'floor_extent_m': float(camera_radius + np.max(np.abs(target[:2])) + 2),
                     'scope': 'Kinematic references; dynamics and tracking not evaluated',
                     'source_motion_kind': config.get('source_motion_kind', 'kimodo_generated'),
                     'motion_derivation': 'Native sources preserved; nearest proper local rotations and root translations define one FK scene state',
                     'foot_contacts_semantics': 'native generator predictions; not measured contact forces',
                     'foot_contact_names': source_index.get('foot_contact_names', native.get('foot_joint_names', [])),
                     'config_sha256': config_hash(config)}
            json_write(folder / 'scene.json', scene)
            json_write(folder / 'skeleton.json', skeleton)
            np.savez_compressed(folder / 'motion.npz', **arrays)
            scenes.append({'id': scene_id, 'path': str(folder.relative_to(out)), 'count': count,
                           'family_id': family['id'],
                           'input_sha256': {name: sha256(folder / name) for name in ['scene.json', 'skeleton.json', 'motion.npz']}})
    report = {'master_layout': master, 'spacing_m': spacing, 'cameras': cameras,
              'native_motion_checks': checks, 'scenes': scenes,
              'cohort_invariant': 'Nested dancer IDs share exact source motion, clock, placement, appearance and cameras',
              'expected': expected_counts(config, len(native['names']))}
    json_write(out / 'scene_index.json', report)
    return report


def expected_counts(config, joints=77):
    groups = len(config['families'])
    counts = config['dancer_counts']
    samples = len(config['capture_times_s'])
    views = 5
    return {'source_clips': sum(len(f['seeds']) for f in config['families']),
            'scene_sequences': groups * len(counts), 'rgb_images': groups * len(counts) * samples * views,
            'person_image_observations': groups * sum(counts) * samples * views,
            'joint_projection_records': groups * sum(counts) * samples * views * joints,
            'source_fps': config['source_fps'], 'frames_per_source': round(config['source_fps'] * config['duration_s'])}
