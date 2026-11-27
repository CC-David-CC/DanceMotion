"""Freeze predictions from both unmodified published wrist fits and a fixed side swap."""
import hashlib
import json
from pathlib import Path
import numpy as np
from wrist_correction import SIDES, predict

import sys
original_rig='--original-rig' in sys.argv
observer='original-observer' if original_rig else 'transfer-observer'
root=Path(__file__).resolve().parent
out=root/observer
base=json.loads((out/'rgb-grid-frozen.json').read_text())
models=root/'pose-evaluation-shared/wrist-model'
manifest=json.loads((models/'manifest.json').read_text())
assert manifest['base_model']==base['model_sha256']
for fold in manifest['folds']:
    path=models/fold['weights']
    assert fold['sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
    name={'ensemble_a-10':'arm-fit','ensemble_b-10':'step-fit'}[fold['train']]
    with np.load(path) as model:
        rows={k:[predict(p,model['weights']) for p in poses] for k,poses in base['rows'].items()}
    result={**base,'rows':rows,'method':base['method']+' Published '+name+' '+fold['sha256']}
    (out/(name+'-rgb-grid-frozen.json')).write_text(json.dumps(result,allow_nan=False)+'\n')
def swap(p):
    return {**{k:v for k,v in p.items() if not k.endswith('_wrist')},
            **{s+'_wrist':p[t+'_wrist'] for s,t in zip(SIDES,reversed(SIDES)) if t+'_wrist' in p}}
result={**base,'rows':{k:[swap(p) for p in poses] for k,poses in base['rows'].items()},'method':base['method']+' Fixed side swap.'}
(out/'swap-rgb-grid-frozen.json').write_text(json.dumps(result,allow_nan=False)+'\n')
