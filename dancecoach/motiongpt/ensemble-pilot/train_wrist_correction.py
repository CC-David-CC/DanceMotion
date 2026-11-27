"""Two reciprocal, whole-scene splits. Fixed ridge penalty; no test-time label inputs."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from reference_assignment import reference_assignment
from wrist_correction import features, predict, SIDES

root=Path(__file__).resolve().parent
folder=root/'pose-evaluation-shared'
bundle=folder/'wrist-model'
bundle.mkdir(exist_ok=True)
mapping=json.loads((folder/'images.json').read_text())
keys={path:k for k,path in mapping.items()}
frozen=folder/'rgb-grid-frozen.json'
data=json.loads(frozen.read_text())
scenes=sorted((root/'scenes').glob('*-10'))
sets={}
models={}
manifest=dict(frozen_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),base_model=data['model_sha256'],
              ridge=4.,training='Per-side normalized wrist coordinate, matched torsos and reported wrists only. Unpenalized intercept.',folds=[])
for scene in scenes:
    captures=scene/'blender-shared'
    report=json.loads((captures/'report.json').read_text())
    samples=defaultdict(list)
    sets[scene.name]=[]
    for track in report['tracks']:
        with np.load(root/track['source']/'motion.npz') as clip:
            digest=hashlib.sha256(clip['positions_y_up'].tobytes()).hexdigest()
        sets[scene.name].append(digest)
    for view in ('front','side','diagonal','low','orbit'):
        with np.load(captures/(view+'.npz')) as labels:
            for idx,tick in enumerate(labels['ticks']):
                path=captures/view/f'{tick:04}.png'
                poses=data['rows'][keys[str(path.relative_to(root))]]
                xy=labels['uv_px'][idx]
                pairs,_=reference_assignment(poses,xy,report['joints'])
                for d,person in pairs.items():
                    pose=poses[d]
                    values,center,scale=features(pose)
                    for side in SIDES:
                        name=side+'_wrist'
                        if name in pose:
                            target=(xy[person,report['joints'].index(name)]-center)/scale
                            samples[side].append((values,target))
    fitted=[]
    for side in SIDES:
        x,y=map(np.array,zip(*samples[side]))
        penalty=4.*np.eye(x.shape[1])
        penalty[0,0]=0
        fitted.append(np.linalg.solve(x.T@x+penalty,x.T@y))
    output=bundle/(scene.name+'.npz')
    np.savez_compressed(output,weights=np.stack(fitted))
    models[scene.name]=output
    manifest['folds'].append(dict(train=scene.name,source_motion_sha256=sets[scene.name],
                                  wrist_examples={s:len(samples[s]) for s in SIDES},
                                  weights=output.name,sha256=hashlib.sha256(output.read_bytes()).hexdigest()))
assert len(scenes)==2 and not set.intersection(*(set(v) for v in sets.values()))
for mode in ('ridge','swap'):
    predictions={}
    for k,path in mapping.items():
        test=Path(path).parts[1]
        train,=set(models)-{test}
        poses=data['rows'][k]
        if mode=='ridge':
            with np.load(models[train]) as model:
                predictions[k]=[predict(p,model['weights']) for p in poses]
        else:
            predictions[k]=[{**{j:v for j,v in p.items() if not j.endswith('_wrist')},
                             **{s+'_wrist':p[t+'_wrist'] for s,t in zip(SIDES,reversed(SIDES)) if t+'_wrist' in p}}
                            for p in poses]
    result={**data,'rows':predictions,'method':data['method']+' '+mode+' wrist comparator.'}
    (folder/(mode+'-rgb-grid-frozen.json')).write_text(json.dumps(result,allow_nan=False)+'\n')
(bundle/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
