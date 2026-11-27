"""Bind the verified images to the measured arm action, its physical trial and its text source."""
import json
from pathlib import Path
import sys

import numpy as np

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from label_support import digest,physical_labels

captures=[]
for row in json.loads((here/'capture.json').read_text()):
    folder=here.parent/'shards'/row['shard']
    completion=json.loads((folder/'completion.json').read_text())
    physics=json.loads((folder/'motion-check.json').read_text())['physics']
    assert physics['passed'] and physics['motion']['action_pass'] and not physics['pose_violations']
    check=json.loads((folder/'capture-check.json').read_text())
    with np.load(folder/'training.npz') as pack:
        assert pack['group'].item()==row['group']==completion['group']
        assert pack['rgb'].shape[:3]==(2,row['frames'],4)
        assert all(room['physics_ticks']==row['frames'] for room in check.values())
        labels=physical_labels(folder,pack['time_s'],pack['xyz'])
        # The size-adjusted 3D wrist and shoulder heights are in the same Z-up capture frame.
        side=int(row['skill']=='raise-right')
        wrist=pack['xyz'][:,20+side,2]-pack['xyz'][:,16+side,2]
        assert wrist[0]<0 and wrist[-1]<0 and wrist.max()>0
        assert completion['images']==8*row['frames']
        labels['raised_wrist_minus_shoulder_m']=wrist
        np.savez_compressed(folder/'physical-labels.npz',**labels)
    captures.append(dict(**row,images=completion['images'],originals=completion['originals'],
                         pack_sha256=digest(folder/'training.npz'),labels_sha256=digest(folder/'physical-labels.npz'),
                         wrist_peak_above_shoulder_m=float(wrist.max()),max_prepared_error_cm=physics['peak_cm'],
                         max_source_error_cm=physics['generated_peak_cm']))
assert len({r['group'] for r in captures})==2 and len(captures)==6
summary=dict(label_scope='Prepared planted left/right raise; measurements use realized poses. Source fidelity is reported separately.',
             images=sum(r['images'] for r in captures),sources=2,trials=captures)
(here/'verification.json').write_text(json.dumps(summary,indent=2)+'\n')
print(summary['images'])
