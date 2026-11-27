"""Stress frozen stereo detections with delayed and dropped deliveries at 50 Hz."""
import json
from pathlib import Path
import sys
import numpy as np

here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path[:0]=[str(root/'observer/single_view'),str(root/'motiongpt')]
from evaluate_async_fusion import received_indices
from infer_wave_tracker import supported_excursions
from run_standing_suite import wave_crossings
from triangulate import reconstruct


controls=json.loads((here/'wave-negative-controls-with-raise.json').read_text())
cases={k:v['trial'] for k,v in controls.items()}
cases['long_wave']='right-wave-261125451/standing-controller-50hz-d450'
base=root/'motiongpt/standing-set/candidates'
report={'fps':50,'trials_per_delayed_view':20,'drop_probability_each_camera':.02,'cases':{}}
raw={}
for name,trial in cases.items():
    cal_trial=trial if name=='long_wave' else cases['wave']
    cams=json.loads((base/cal_trial/'blender-views/calibration-and-joints.json').read_text())['views']
    path=('wave-kernel-with-raise-predictions.npz' if name=='long_wave' else f'control-{name}-with-raise-predictions.npz')
    with np.load(here/path) as data:
        pixels={v:data[('451_'+v+'_pixels') if name=='long_wave' else v] for v in cams}
    with np.load(base/trial/'motion.npz') as data:
        truth=data['positions_y_up'][:,21]-data['positions_y_up'][:,17]
    reference=[f for _,f in wave_crossings(truth[:,0],truth[:,1]>0) if f]
    expected=sum(len(b)//2 for b in reference)
    clean=reconstruct(pixels,cams)
    t=np.arange(len(clean))
    modes={}
    for delayed in cams:
        rows=[]
        for seed in range(20):
            rng=np.random.default_rng(261125+seed)
            lost={v:rng.random(len(t))<.02 for v in cams}
            lag={v:rng.integers(1,5,len(t)) if v==delayed else np.zeros(len(t),int) for v in cams}
            ids={v:received_indices(lag[v],lost[v]) for v in cams}
            latest=np.logical_and.reduce([i>=0 for i in ids.values()])
            match=~np.logical_or.reduce(list(lost.values()))
            partial={v:p[ids[v][latest]] for v,p in pixels.items()}
            held={v:np.full_like(p,np.nan) for v,p in pixels.items()}
            for v in cams:held[v][latest]=partial[v]
            xyz=np.full_like(clean,np.nan)
            xyz[latest]=reconstruct(partial,cams)
            row={}
            for mode,points,seen,ok,gap in [('latest',xyz,held,latest,0),('matched',clean,pixels,match,0),
                                            ('matched_short_gap',clean,pixels,match,2)]:
                observed=np.where(ok[:,None,None],points,np.nan)
                bouts=[f for _,f in supported_excursions(observed,seen,max_missing=gap) if f]
                frames=[i for b in bouts for i in b]
                assert all(ok[i] for i in frames)
                count=sum(len(b)//2 for b in bouts)
                same_structure=[len(b) for b in bouts]==[len(b) for b in reference]
                offsets=([int(i-j) for b,ref in zip(bouts,reference) for i,j in zip(b,ref)] if same_structure else [])
                row[mode]=dict(count=count,frames=bouts,valid=int(ok.sum()),correct_count=count==expected,
                    aligned=same_structure and all(abs(x)<=4 for x in offsets),offset_ticks=offsets)
            rows.append(row)
        raw[name+'_'+delayed]=rows
        modes[delayed]={mode:dict(correct_counts=sum(r[mode]['correct_count'] for r in rows),
            matched_structure_and_timing=sum(r[mode]['aligned'] for r in rows),
            observed_counts=sorted(set(r[mode]['count'] for r in rows))) for mode in rows[0]}
    report['cases'][name]=dict(true_excursions=reference,true_cycles=expected,by_delayed_view=modes)
(here/'wave-delivery-trials.json').write_text(json.dumps(raw,separators=(',',':'))+'\n')
(here/'wave-delivery-results.json').write_text(json.dumps(report,indent=2)+'\n')
