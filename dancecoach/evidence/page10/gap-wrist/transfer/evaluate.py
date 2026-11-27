"""Score already-saved RGB decisions using held-out performance geometry."""
from pathlib import Path
import hashlib
import json
import numpy as np

here=Path(__file__).resolve().parent
page=here.parents[1]
root=page.parents[1]
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
run=json.loads((here/'run.json').read_text())
protocol=json.loads((here/'protocol.json').read_text())
training=json.loads((page/'wave-kernel-with-raise-results.json').read_text())
assert run['protocol']==digest(here/'protocol.json') and run['predictions']==digest(here/'predictions.npz')
assert run['weights']==training['weights_sha256']
source=training['source_hashes']
assert not {source[str(k)] for k in training['train']} & {source[str(k)] for k in protocol['seeds']}

def direction(p):
    lengths=np.linalg.norm(np.diff(p,axis=1),axis=2)
    valid=np.isfinite(p).all(axis=(1,2)) & (lengths.min(axis=1)>=2) & ((p>=0)&(p<=320)).all(axis=(1,2))
    return np.where(valid,np.sign(p[:,0,1]-p[:,2,1]),0).astype(int)

results={}
with np.load(here/'predictions.npz') as predictions:
    for seed in protocol['seeds']:
        path=root/f'motiongpt/standing-set/candidates/right-wave-261125{seed}/standing-controller-50hz-d450/blender-views/calibration-and-joints.json'
        cams=json.loads(path.read_text())['views']
        for view in protocol['views']:
            key=f'{seed}_{view}'
            pixels=np.array(cams[view]['pixels'])[::protocol['stride_at_50hz'],[17,19,21]]
            truth=np.sign(pixels[:,0,1]-pixels[:,2,1]).astype(int)
            assert np.all(truth!=0)
            methods={}
            for rule in protocol['rules']:
                signs=np.stack([direction(predictions[key+'_'+name]) for name in rule.split('_')])
                calls=np.where(np.all(signs==signs[0],axis=0),signs[0],0)
                assert calls.shape==truth.shape
                above=int((calls>0).sum())
                hits=int(((calls>0)&(truth>0)).sum())
                positives=int((truth>0).sum())
                passed=(above==0 if not positives else (above>0 and hits/above>=.90 and hits/positives>=.50))
                methods[rule]=dict(calls=calls.tolist(),reported=int(np.count_nonzero(calls)),
                                   correct=int(((calls!=0)&(calls==truth)).sum()),above_calls=above,above_correct=hits,
                                   passed=passed)
            results[key]=dict(calibration_sha256=digest(path),truth=truth.tolist(),above=positives,methods=methods)
report=dict(run=run,results=results,passing_rules=[rule for rule in protocol['rules']
            if all(row['methods'][rule]['passed'] for row in results.values())])
(here/'results.json').write_text(json.dumps(report,indent=2)+'\n')
for key,r in results.items():
    print(key,len(r['truth']),r['above'],[(k,m['reported'],m['correct'],m['above_calls'],m['above_correct']) for k,m in r['methods'].items()])
print(report['passing_rules'])
