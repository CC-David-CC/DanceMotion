"""Index a verified eight-camera performance on the render host."""
import argparse
from hashlib import sha256
from socket import gethostname
import json
from pathlib import Path

import numpy as np


def index(folder):
    meta=json.loads((folder/'motion-check.json').read_text())
    reports=json.loads((folder/'capture-check.json').read_text())
    quality=json.loads((folder/'view-quality.json').read_text())
    rooms=('studio','rehearsal')
    physics=meta['physics']
    assert physics['qualified']
    if physics.get('support_mode')=='single-leg balance':
        assert physics['original_pass'] and physics['action_pass'] and physics['sole_only_steps']==physics['steps']
        assert physics['peak_error_cm']<1 and physics['final_error_cm']<1
    else:
        assert physics['both_shoes_loaded_steps']==physics['steps']
    assert set(quality)==set(reports)==set(rooms)
    images=0
    with np.load(folder/'training.npz') as pack:
        times=pack['time_s']
        names=pack['cameras'].tolist()
        assert pack['rooms'].tolist()==list(rooms)
        assert len(names)==8 and len(set(names))==8
        assert pack['split_group'].item()==meta['split_group'] and pack['joint_names'].tolist()==meta['joint_names']
        assert pack['rgb'].shape==(2,len(times),8,48,64,3)
        assert pack['joints_rgb_px'].shape==(2,len(times),8,20,2)
        np.testing.assert_allclose(np.diff(times),.02,atol=1e-9)
        for room in rooms:
            labels=folder/room/'joint-view-labels.npz'
            manifest=folder/room/'capture-50hz.json'
            assert sha256(labels.read_bytes()).hexdigest()==quality[room]['archive_sha256']
            assert sha256(manifest.read_bytes()).hexdigest()==quality[room]['camera_manifest_sha256']
            with np.load(labels) as archive:
                assert archive['cameras'].tolist()==names
                np.testing.assert_array_equal(archive['time_s'],times)
                assert archive['first_surface_class'].shape==(len(times),8,20)
            assert reports[room]['images']==len(times)*8
            assert reports[room]['joints_per_image']==20
            images+=reports[room]['images']
    record=dict(controller_trial=meta['controller_trial'],source=physics['source'],source_sha256=physics['source_sha256'],
                rig_sha256=physics['rig_sha256'],split_group=meta['split_group'],peak_error_cm=physics['peak_error_cm'],
                final_error_cm=physics['final_error_cm'],rooms=rooms,cameras=names,frames_per_camera=len(times),images=images,
                physical_landmarks_per_exposure=20,pack_sha256=sha256((folder/'training.npz').read_bytes()).hexdigest(),
                full_capture_host=gethostname().split('.')[0],full_capture_directory=str(folder.resolve()))
    (folder/'inventory.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    index(parser.parse_args().folder)
