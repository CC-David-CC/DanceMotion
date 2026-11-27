"""Evaluate frozen counts and isolate how much the observed gaps explain."""
import hashlib
import json
from pathlib import Path

import numpy as np
from count_observed_waves import count

here = Path(__file__).resolve().parent
folder = here/'arm-heatmap-transfer'
native = folder/'observed-wave-counts.json'
frozen = json.loads(native.read_text())
trial, = (here/'composed-half-speed').glob('*body1.1*')
with np.load(trial/'motion.npz') as a:
    truth = a['positions_y_up'][:,[16,17,19,21],:][:,:,[0,2,1]].copy()
truth[:,:,1]*=-1
report = dict(observer_sha256=hashlib.sha256(native.read_bytes()).hexdigest(),fps=50,
              method='Right wrist above right elbow. Count pairs of alternating 8 cm wrist crossings relative to the right shoulder along the horizontal shoulder axis. Restart at each missing arm sample. All coordinates in physical meters.',
              full_reference=count(truth),conditions={})
assert len(report['full_reference']['repetitions'])==2
for name,stats in frozen['conditions'].items():
    scene,pair=name.rsplit('-',1)
    with np.load(folder/scene/'background-weights'/f'{pair}-arm-observations.npz') as a:
        masked=np.where(np.isfinite(a['xyz']),truth,np.nan)
    report['conditions'][name]=dict(rgb=stats,reference_at_observed_samples=count(masked))
print([(k,len(v['reference_at_observed_samples']['repetitions']),v['reference_at_observed_samples']['crossings']) for k,v in report['conditions'].items()])
print(report['full_reference'])
(here.parents[2]/'site/6/planted-wave-rgb-counts.json').write_text(json.dumps(report,indent=2)+'\n')
