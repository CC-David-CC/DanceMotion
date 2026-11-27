"""Fit per-view projected wrist height, choosing ridge settings by held-out training motion."""
from pathlib import Path
import json
import sys
import numpy as np

here=Path(__file__).resolve().parent
standing=here.parents[2]/'motiongpt/standing-set'
sys.path.insert(0,str(standing/'proportion-transfer-bank'))
from learn_elevation import features, training, clearance, source_hash, read, digest
from fit_grouped_elevation import fit,predict

test=clearance/'right-retry/equal-rate'
def rows(folder):
    meta=read(folder/'images.json')
    pairs={}
    for row in read(folder/'vitpose-native.json')['rows']:
        m=meta[row['case']]
        for side in (0,1):
            pairs.setdefault((m['clip'],m['tick'],side),{})[m['view']]=features(row['poses'],side)
    for (clip,tick,side),pair in sorted(pairs.items()):
        for view,companion in [('front','orbit'),('orbit','front')]:
            x=pair[view]
            other=pair[companion]
            yield (clip,view,tick,side),{'single':x,'paired':None if x is None or other is None else x+other}

if __name__=='__main__':
    train={'single':[],'paired':[]}
    targets={}
    groups={}
    for (clip,view,tick,side),xs in rows(training):
        if (clip,view) not in targets:
            folder=training/clip/'capture'
            targets[clip,view]=np.load(folder/(view+'-targets.npy'))[:,0]
            seed=read(folder/'scene.json')['source']['seed']
            src=clearance/f'clearance-{seed}' if clip.startswith('clearance') else training/f'raise-training-{seed}'
            groups[clip]=source_hash(src/'motion.npz')
        arm=targets[clip,view][tick,[16+side,18+side,20+side]]
        y=(arm[0,1]-arm[2,1])/np.linalg.norm(np.diff(arm,axis=0),axis=1).sum()
        for method,x in xs.items():
            if x is not None:train[method].append((x,y,groups[clip]))

    sources=[standing/'raise-right',clearance/'reserved-raises/reserved-2611253102']
    assert not set(groups.values()).intersection(source_hash(p/'motion.npz') for p in sources)
    settings={}
    for method,data in train.items():
        x,y,g=map(np.array,zip(*data))
        options=[]
        for quad in (False,True):
            for penalty in (.001,.01,.1,1):
                errors=[]
                for held in np.unique(g):
                    keep=g!=held
                    candidate=fit(x[keep],y[keep],g[keep],quad,penalty)
                    errors.append(np.abs(predict(candidate,x[~keep])-y[~keep]).mean())
                options.append((np.mean(errors),quad,penalty))
        mae,quad,penalty=min(options)
        path=here/(method+'-view-height.npz')
        np.savez(path,**fit(x,y,g,quad,penalty),source_hashes=np.unique(g))
        settings[method]=dict(weights_sha256=digest(path),training_rows=len(y),grouped_mae=mae,
                              unique_motions=len(np.unique(g)),quadratic=quad,penalty=penalty)
    assert read(training/'vitpose-native.json')['model_hashes']==read(test/'vitpose-native.json')['model_hashes']
    models={m:np.load(here/(m+'-view-height.npz')) for m in train}
    decisions=[]
    for (clip,view,tick,side),xs in rows(test):
        decisions.append(dict(take=clip,view=view,tick=tick,side=('left','right')[side],
                              raw=None if xs['single'] is None else xs['single'][0],
                              **{m:predict(model,xs[m]) for m,model in models.items()}))
    frozen=here/'corrected-view-heights.json'
    frozen.write_text(json.dumps(decisions,separators=(',',':'))+'\n')
    results=[]
    for b in read(here/'scores.json')['results']:
        subset=[r for r in read(frozen) if all(r[k]==b[k] for k in ('take','view','side'))]
        assert [r['tick'] for r in subset]==list(range(len(b['reference'])))
        actual={i for i,v in enumerate(b['reference']) if v}
        for method in ('raw','single','paired'):
            runs=[]
            for r in subset:
                if r[method] is None or r[method]<=0:continue
                i=r['tick']
                if not runs or runs[-1][-1]!=i-1:runs.append([])
                runs[-1].append(i)
            span=max((s for s in runs if len(s)>=3),key=len,default=[])
            union=set(span)|actual
            results.append(dict(take=b['take'],view=b['view'],side=b['side'],method=method,ticks=span,
                reference_ticks=sorted(actual),iou=len(set(span)&actual)/len(union) if union else None))
    (here/'corrected-duration-results.json').write_text(json.dumps(dict(training=settings,
        training_predictions_sha256=digest(training/'vitpose-native.json'),frozen_sha256=digest(frozen),results=results),indent=2)+'\n')
    for r in results:
        if r['side']=='right' or r['ticks']:print(r['take'],r['view'],r['side'],r['method'],len(r['ticks']),r['iou'])
