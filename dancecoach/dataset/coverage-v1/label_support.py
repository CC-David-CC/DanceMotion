"""Join realized knee geometry and native sole loads to the training-partition camera exposures."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

root = Path(__file__).resolve().parent
out = root / 'support-labels'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def physical_labels(folder, times, camera_world):
    model = ET.parse(folder / 'actuated_model.xml')
    dt = float(model.find('option').attrib['timestep'])
    with np.load(folder / 'trajectory.npz') as src:
        names = src['landmarks'].tolist()
        xyz = src['actual']
        loads = src['load_N']
        np.testing.assert_array_equal(times, src['time_s'])
    # The first nine packed joints use the same pelvis-through-ankle order.
    np.testing.assert_allclose(camera_world[:, :9], xyz[:, :9], atol=1e-7, rtol=0)
    np.testing.assert_allclose(np.diff(times), .02, atol=1e-10, rtol=0)
    steps = np.rint(times / dt).astype(int)
    np.testing.assert_allclose(steps * dt, times, atol=1e-10, rtol=0)
    assert steps[0] == 0 and loads.shape == (steps[-1], 3)
    assert np.isfinite(loads).all() and (loads >= 0).all()
    stride = int(steps[1])
    assert np.all(np.diff(steps) == stride)
    mean = np.full((len(times), 3), np.nan)
    mean[1:] = loads.reshape(len(times)-1, stride, 3).mean(axis=1)
    # Independent interval check, preserving total impulse for each contact channel.
    np.testing.assert_allclose((mean[1:] * np.diff(times)[:, None]).sum(axis=0),
                               dt * loads.sum(axis=0), rtol=1e-10, atol=1e-9)
    knees = []
    for side in ('left', 'right'):
        hip, knee, ankle = [xyz[:, names.index(f'{side}_{joint}')] for joint in ('hip', 'knee', 'ankle')]
        thigh, shin = knee-hip, ankle-knee
        assert (np.linalg.norm(thigh, axis=1) > 0).all() and (np.linalg.norm(shin, axis=1) > 0).all()
        knees.append(np.degrees(np.arctan2(np.linalg.norm(np.cross(thigh, shin), axis=1),
                                          np.sum(thigh*shin, axis=1))))
    flexion = np.column_stack(knees)
    assert np.isfinite(flexion).all()
    return dict(time_s=times, mean_floor_normal_N=mean, knee_bend_deg=flexion)


def main():
    release = json.loads((root/'release.json').read_text())
    out.mkdir(exist_ok=True)
    trials, scenes, by_shard = {}, [], {}
    for row in release['shards']:
        if row['split'] != 'train':
            continue
        pack = root.parent/row['packed']
        folder = pack.parent
        assert digest(pack) == row['sha256']
        trace = digest(folder/'trajectory.npz')
        with np.load(pack) as data:
            assert data['group'].item() == row['group']
            times, xyz = data['time_s'], data['xyz']
            labels = physical_labels(folder, times, xyz)
            count = len(times)*len(data['rooms'])*len(data['cameras'])
        assert count == row['images']
        dest = out/(trace+'.npz')
        if trace not in trials:
            np.savez_compressed(dest, **labels)
            trials[trace] = dict(file=dest.name, sha256=digest(dest), source=row['group'], skill=row['skill'],
                                 build=row['build'], frames=len(times),
                                 trajectory=str((folder/'trajectory.npz').relative_to(root.parent)),
                                 model_sha256=digest(folder/'actuated_model.xml'))
        else:
            assert trials[trace]['source'] == row['group'] and trials[trace]['model_sha256'] == digest(folder/'actuated_model.xml')
            with np.load(dest) as existing:
                for key,value in labels.items():
                    np.testing.assert_array_equal(existing[key], value)
        by_shard[row['shard']] = trace
        scenes.append(dict(pack=row['packed'],sha256=row['sha256'],images=count,
                           subjects=[dict(id='dancer_001',trace=trace,start_tick=0,end_tick=len(times)-1)]))

    for row in release['multi_person']:
        if row['split'] != 'train':
            continue
        pack = root.parent/row['packed']
        assert digest(pack) == row['sha256']
        with np.load(pack) as data:
            times = data['time_s']
            subjects = []
            for i,subject in enumerate(row['subjects']):
                trace = by_shard[subject['shard']]
                start, end = subject['source_start_tick'], subject['source_end_tick']
                assert data['subjects'][i] == subject['id'] and data['groups'][i] == trials[trace]['source']
                with np.load(root.parent/trials[trace]['trajectory']) as src:
                    np.testing.assert_array_equal(src['time_s'][start:end+1], times)
                    expected = src['actual'][start:end+1,:9] + subject['translation_m']
                    for room_xyz in data['world_m']:
                        np.testing.assert_allclose(room_xyz[:,i,:9],expected,rtol=0,atol=1e-7)
                subjects.append(dict(id=subject['id'],trace=trace,start_tick=start,end_tick=end))
            count = len(times)*len(data['rooms'])*len(data['cameras'])
        scenes.append(dict(pack=row['packed'],sha256=row['sha256'],images=count,subjects=subjects))

    total = sum(scene['images'] for scene in scenes)
    assert total == sum(row['images'] for row in release['shards'] if row['split']=='train') + sum(
        room['images'] for row in release['multi_person'] if row['split']=='train' for room in row['rooms'].values())
    manifest = dict(split='train',images=total,trials=trials,scenes=scenes,
                    knee_columns=['left','right'],force_columns=['left_sole','right_sole','other_floor_contact'])
    (out/'index.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'{len(trials)} physical trajectories, {len(scenes)} camera packs, {total} images')


if __name__ == '__main__':
    main()
