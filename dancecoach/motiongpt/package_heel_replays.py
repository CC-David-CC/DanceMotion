"""Package paired physics samples at the exact frame times selected by the renderer."""
import json
from pathlib import Path
import shutil

import numpy as np

root = Path(__file__).resolve().parents[1]
destination = root / 'site/6/heel-rise'
for scale in ('0.9', '1.1'):
    source = root / 'motiongpt/standing-set/powered-heel-rise/forefoot-feedback' / scale
    with np.load(source/'rollout.npz') as saved:
        samples = np.column_stack((saved['time_s'], saved['heel_z_m']*100,
                                   saved['sole_section_load_N'][:,:,4:].sum(axis=2)))[::2]
        assert samples.shape == (175, 5)
        (destination/f'{scale}.json').write_text(json.dumps(samples.round(3).tolist()))
    shutil.copyfile(source/'preview.mp4', destination/f'{scale}.mp4')

catalog_path = destination.parent / 'events.json'
catalog = json.loads(catalog_path.read_text())
for scale, size in (('0.9', 'shorter'), ('1.1', 'taller')):
    frame = 75
    sim, left, right, force_l, force_r = json.loads((destination/f'{scale}.json').read_text())[frame]
    event = dict(id=f'powered-heel-hold-{size}', session='Powered bilateral heel rise on shorter and taller rigs',
                 subject=f'{size} simulated dancer at {scale} stature scale',
                 label=f'{size.capitalize()} dancer heel height and forefoot load at the 3.02 s hold sample',
                 video='heel-rise/', scale=scale, frame=frame, start_s=frame/25, end_s=(frame+1)/25,
                 simulation_time_s=sim, heel_height_cm=dict(left=round(left,1),right=round(right,1)),
                 forefoot_normal_load_N=dict(left=round(force_l),right=round(force_r)),
                 producer='MuJoCo free-root forefoot-feedback rollout, 50 Hz saved physics, 25 fps replay',
                 method='Minimum world-space heel section height above floor and summed normal load on each foot’s two distal sole sections.',
                 scope='Rounded simulation measurements from one authored rise on each rig at the same instant.')
    catalog['events'] = [e for e in catalog['events'] if e['id'] != event['id']]
    catalog['events'].append(event)
catalog_path.write_text(json.dumps(catalog, ensure_ascii=False, indent=2)+'\n')
