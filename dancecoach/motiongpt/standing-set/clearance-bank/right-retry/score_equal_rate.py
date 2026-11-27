"""Compare a 0.4 s sampled wrist hold on a common clock with full-rate MuJoCo reference."""
import json
from pathlib import Path
import sys
import numpy as np

here=Path(__file__).resolve().parent
dest=here/'equal-rate'
bank=here.parent
sys.path.insert(0,str(bank.parent/'proportion-transfer-bank'))
from learn_elevation import inputs,read,digest
from fit_grouped_elevation import weights_file,predict


def hold(y,times,n):
    windows=[(min(y[i:i+n]),i) for i in range(len(y)-n+1) if None not in y[i:i+n]]
    if not windows:
        return None
    value,start=max(windows,key=lambda p:p[0])
    end=start+n-1
    assert np.isclose(times[end]-times[start],.4)
    return dict(level=float(value),start_s=round(float(times[start]),2),end_s=round(float(times[end]),2))


observed={}
prior=read(here/'results.json')
assert digest(weights_file)==prior['weights_sha256']['grouped']
assert read(dest/'vitpose-native.json')['model_hashes']==read(here/'vitpose-native.json')['model_hashes']
with np.load(weights_file) as model:
    for (take,tick,side),features in inputs(dest):
        trace=observed.setdefault(take,{}).setdefault(('left','right')[side],[])
        assert tick==len(trace)
        trace.append(predict(model,features))
(dest/'frozen.json').write_text(json.dumps(observed,indent=2)+'\n')

results={}
for side,offset in [('left',0),('right',1)]:
    takes={}
    for take,src in [('original',bank.parent/'raise-right'),('retry',bank/'reserved-raises/reserved-2611253102')]:
        run=src/'standing-controller-50hz-d450-world-arms2x'
        assert read(run/'report.json')['rig_sha256']==prior['rig_sha256']
        shots=read(dest/take/'capture/scene.json')['shots']
        ticks=[s['source_tick'] for s in shots if s['view']=='front']
        with np.load(run/'motion.npz') as sim:
            times=sim['time_s']
            arm=sim['positions_y_up'][:,[16+offset,18+offset,20+offset]]
        heights=(arm[:,2,1]-arm[:,0,1])/np.linalg.norm(np.diff(arm,axis=1),axis=2).sum(1)
        sampled=heights[ticks].tolist()
        estimates=observed[take][side]
        assert len(estimates)==len(ticks)
        masked=[y if v is not None else None for y,v in zip(sampled,estimates,strict=True)]
        takes[take]=dict(samples=len(ticks),missing_times_s=[round(times[t],2) for t,v in zip(ticks,estimates) if v is None],
                         learned=hold(estimates,times[ticks],3),matched_reference=hold(masked,times[ticks],3),
                         sampled_reference=hold(sampled,times[ticks],3),full_reference=hold(heights.tolist(),times,21))
    changes={key:round(takes['retry'][key]['level']-takes['original'][key]['level'],5)
             if all(t[key] for t in takes.values()) else None
             for key in ('learned','matched_reference','sampled_reference','full_reference')}
    results[side]=dict(takes=takes,retry_minus_original=changes)
    print(side,changes,takes['original']['missing_times_s'],takes['retry']['missing_times_s'])
report=dict(unit='world vertical wrist height above its shoulder divided by physical arm length',
            span_s=.4,camera_hz=5,physics_hz=50,weights_sha256=digest(weights_file),results=results)
(dest/'results.json').write_text(json.dumps(report,indent=2)+'\n')
