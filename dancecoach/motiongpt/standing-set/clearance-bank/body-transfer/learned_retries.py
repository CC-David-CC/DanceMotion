"""Compare a frozen learned height regressor with calibrated triangulation on paired takes."""
import json
from pathlib import Path
import sys
import argparse

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]/'proportion-transfer-bank'))
from learn_elevation import inputs, source_hash, bundle, estimate_height, digest

from fit_grouped_elevation import weights_file, predict
parser=argparse.ArgumentParser()
parser.add_argument('--grouped',action='store_true')
grouped=parser.parse_args().grouped
if grouped:
    bundle=weights_file
    estimate_height=predict
prefix='grouped' if grouped else 'learned'
folders = (here,here.with_name('body-transfer-retry'))
frozen = {}
sources = {}
with np.load(bundle) as model:
    for folder in folders:
        observations = {}
        for (clip,tick,side),x in inputs(folder):
            if side != 0:
                continue
            if clip not in observations:
                identity=source_hash(folder/clip/'motion.npz')
                assert identity not in model['source_hashes']
                sources.setdefault(folder.name,{})[clip]=identity
                observations[clip]=[]
            assert tick==len(observations[clip])
            observations[clip].append(estimate_height(model,x))
        frozen[folder.name]=observations
    training_count=len(model['source_hashes'])
assert len(set(sources[folders[0].name].values()) | set(sources[folders[1].name].values()))==2
(here/f'{prefix}-retry-observations.json').write_text(json.dumps(dict(
    model_sha256=digest(bundle),training_sources=training_count,source_hashes=sources,heights=frozen),indent=2)+'\n')

stereo=json.loads((here/'stereo-retry-observations.json').read_text())
rows=[]
for clip in sorted(frozen[here.name]):
    takes=[]
    for folder,geometry in zip(folders,stereo,strict=True):
        with np.load(folder/clip/'capture/mesh.npz') as saved:
            arm=saved['xyz'][:,0,[16,18,20]]
        lengths=np.linalg.norm(np.diff(arm,axis=1),axis=2).sum(1)
        np.testing.assert_allclose(lengths,lengths[0],rtol=1e-5)
        truth=(arm[:,2,2]-arm[:,0,2])/lengths
        estimated=frozen[folder.name][clip]
        assert len(estimated)==len(truth)==len(geometry[clip])==12
        assert all(r['tick']==t for t,r in enumerate(geometry[clip]))
        # Scale triangulation with the known physical arm length for an evaluation in common units.
        tri=np.array([r['world_height_cm']/100 for r in geometry[clip]])/lengths
        usable=[v for v in estimated if v is not None]
        takes.append(dict(truth=float(max(truth)),stereo=float(max(tri)),learned=max(usable,default=None),
                          learned_count=len(usable),truth_tick=int(np.argmax(truth)),
                          learned_tick=max((i for i,v in enumerate(estimated) if v is not None),key=estimated.__getitem__,default=None)))
    a,b=takes
    delta={key:b[key]-a[key] if a[key] is not None and b[key] is not None else None for key in ('truth','stereo','learned')}
    rows.append(dict(build=clip,original=a,retry=b,peak_change=delta))
report=dict(unit='Vertical wrist height relative to shoulder in physical arm lengths',model_sha256=digest(bundle),
            geometry='Triangulated height normalized with the known rig arm length for evaluation.',rows=rows)
(here/f'{prefix}-retry-results.json').write_text(json.dumps(report,indent=2)+'\n')
for r in rows:
    print(r['build'],r['original']['learned_count'],r['retry']['learned_count'],r['peak_change'])
