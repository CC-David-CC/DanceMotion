"""Keep upstream wrist availability fixed. Decode held-out crop predictions to source pixels."""
from pathlib import Path
import copy
import hashlib
import json
import numpy as np

here=Path(__file__).resolve().parent
import sys
physical='--physical' in sys.argv
model_folder=here/'physical' if physical else here
root=here.parent
for observer in ('transfer-observer','original-observer'):
    folder=root/observer
    base=json.loads((folder/'rgb-grid-frozen.json').read_text())
    uv=np.load(model_folder/(observer+'.npy'))
    keys=json.loads((here/(observer+'.json')).read_text())
    assert uv.shape==(len(keys),2,2)
    # A fixed random cycle assigns every detection another detection's normalized output.
    rng=np.random.default_rng(731)
    order=rng.permutation(len(keys))
    shuffled=uv.copy()
    shuffled[order]=uv[np.roll(order,1)]
    for label,outputs in [('rgb-heatmap',uv),('shuffled-heatmap',shuffled)]:
        if physical:label='physical-'+label
        result=copy.deepcopy(base)
        for (k,i,(x,y,size)),pair in zip(keys,outputs,strict=True):
            pose=result['rows'][k][i]
            for joint,point in zip(('left_wrist','right_wrist'),pair,strict=True):
                if joint in pose:
                    pose[joint]=(point*size+[x,y]).tolist()
        result['method']+=' '+label+' wrist coordinates. Upstream wrist availability retained.'
        result['wrist_weights_sha256']=hashlib.sha256((model_folder/'weights.pt').read_bytes()).hexdigest()
        (folder/(label+'-rgb-grid-frozen.json')).write_text(json.dumps(result,allow_nan=False)+'\n')
