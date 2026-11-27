"""Join staggered group images to the realized knee angles and loads of each dancer."""
import argparse
import json
from pathlib import Path

import numpy as np

from label_support import digest, physical_labels


def summarize(folder):
    root = folder.parents[1]
    check = json.loads((folder / 'group-check.json').read_text())
    pack = folder / 'training.npz'
    assert digest(pack) == check['sha256']
    report = dict(pack_sha256=check['sha256'], split=check['split'], subjects=[],
                  peak_definition="Earliest maximum of the lesser left/right knee flexion in the scene interval, in degrees.",
                  force_interval="Mean over the 20 ms ending at the source tick. Missing when no preceding source interval exists.")
    angles, forces, source_ticks = [], [], []
    with np.load(pack) as data:
        scene_time = data['time_s']
        scene_world = data['world_m']
        classes = data['first_surface_class']
        assert classes.shape == (len(data['rooms']),len(scene_time),len(data['cameras']),2,22)
        ids = data['subjects'].tolist()
        report['images'] = sum(room['images'] for room in check['rooms'].values())
        for index, actor in enumerate(check['subjects']):
            assert ids[index] == actor['id'] and data['groups'][index] == actor['group']
            source = root/'shards'/actor['shard']
            with np.load(source/'geometry.npz') as geo:
                labels = physical_labels(source, geo['time_s'], geo['xyz'])
            ticks = np.arange(actor['source_start_tick'], actor['source_end_tick']+1)
            assert len(ticks) == len(scene_time)
            source_time = labels['time_s'][ticks]
            np.testing.assert_allclose(source_time-source_time[0], scene_time, atol=1e-10, rtol=0)
            knees = labels['knee_bend_deg'][ticks]
            for world in scene_world:
                # Independent angle calculation using only the joints in the paired scene.
                leg = world[:, index]
                thigh, shin = leg[:,1:3]-leg[:,4:6], leg[:,7:9]-leg[:,4:6]
                cosine = (thigh*shin).sum(-1)/(np.linalg.norm(thigh,axis=-1)*np.linalg.norm(shin,axis=-1))
                recovered = 180-np.degrees(np.arccos(np.clip(cosine,-1,1)))
                np.testing.assert_allclose(recovered, knees, atol=1e-7, rtol=0)
            peak = int(np.argmax(knees.min(axis=1)))
            cross = classes[:,:,:,index,4:6] == 3
            report['subjects'].append(dict(**actor,peak_scene_s=float(scene_time[peak]),
                peak_source_s=float(source_time[peak]),peak_source_tick=int(ticks[peak]),
                peak_left_right_deg=knees[peak].tolist(),other_dancer_first_hits_on_knee_rays=int(cross.sum()),
                knee_occlusions_with_another_camera_hitting_subject=int((cross.any(axis=2)&(classes[:,:,:,index,4:6]==2).any(axis=2)).sum()),
                trajectory_sha256=digest(source/'trajectory.npz')))
            angles.append(knees)
            forces.append(labels['mean_floor_normal_N'][ticks])
            source_ticks.append(ticks)
    label_path = folder/'paired-support.npz'
    np.savez_compressed(label_path,time_s=scene_time,subjects=ids,source_tick=np.stack(source_ticks,axis=1),
                        knee_bend_deg=np.stack(angles,axis=1),mean_floor_normal_N=np.stack(forces,axis=1))
    report['labels_sha256'] = digest(label_path)
    report['labels'] = label_path.name
    (folder/'bend-check.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    summarize(parser.parse_args().folder.resolve())
