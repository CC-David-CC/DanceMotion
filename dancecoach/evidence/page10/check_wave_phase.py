"""Evaluate independent camera sampling phases on the frozen 50 Hz RGB estimates."""
import json
from pathlib import Path
import sys
import numpy as np

here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path[:0]=[str(root/'motiongpt'),str(root/'observer/single_view')]
from infer_wave_tracker import supported_excursions
from run_standing_suite import wave_crossings
from triangulate import reconstruct

base=root/'motiongpt/standing-set/candidates'
controls=json.loads((here/'wave-negative-controls-with-raise.json').read_text())
trials={k:v['trial'] for k,v in controls.items()}
trials['long_wave']='right-wave-261125451/standing-controller-50hz-d450'
summary={}
schedules={}
for name,trial in trials.items():
    source=trial if name=='long_wave' else trials['wave']
    cams=json.loads((base/source/'blender-views/calibration-and-joints.json').read_text())['views']
    archive='wave-kernel-with-raise-predictions.npz' if name=='long_wave' else f'control-{name}-with-raise-predictions.npz'
    with np.load(here/archive) as saved:
        img={v:saved['451_'+v+'_pixels' if name=='long_wave' else v] for v in cams}
    with np.load(base/trial/'motion.npz') as motion:
        arm=motion['positions_y_up'][:,21]-motion['positions_y_up'][:,17]
    ref=[f for _,f in wave_crossings(arm[:,0],arm[:,1]>0) if f]
    count=sum(len(f)//2 for f in ref)
    summary[name]={'reference_cycles':count}
    schedules[name]={}
    for step in (10,5):
        trials_at_rate=[]
        ticks=np.arange(len(arm))
        for front_phase in range(step):
            for oblique_phase in range(step):
                ft=ticks[front_phase::step]
                ot=ticks[oblique_phase::step]
                # Common coverage: both policies have access to a bracketing
                # observation. Exact coincidences use only the one capture.
                t=ft[(ft>=ot[0]) & (ft<=ot[-1])]
                right=ot[np.searchsorted(ot,t)]
                left=np.where(right==t,t,right-step)
                alpha=((t-left)/step)[:,None,None]
                nearest=np.where(t-left<=right-t,left,right)
                row=dict(front_phase=front_phase,oblique_phase=oblique_phase,
                         front_ticks=t.tolist(),oblique_left_ticks=left.tolist(),oblique_right_ticks=right.tolist())
                for mode,peer,availability in (
                    ('nearest',img['oblique'][nearest],np.maximum(t,nearest)),
                    ('interpolated',(1-alpha)*img['oblique'][left]+alpha*img['oblique'][right],right)):
                    pixel={'front':img['front'][t],'oblique':peer}
                    xyz=reconstruct(pixel,cams)
                    groups=[t[f].tolist() for _,f in supported_excursions(xyz,pixel) if f]
                    n=sum(len(f)//2 for f in groups)
                    same=[len(f) for f in groups]==[len(f) for f in ref]
                    errors=[abs(i-j) for g,r in zip(groups,ref) for i,j in zip(g,r)] if same else []
                    row[mode]=dict(cycles=n,crossing_ticks=groups,correct=n==count,
                        all_crossings_within_80ms=same and all(d<=4 for d in errors),
                        mean_wait_ms=float(20*(availability-t).mean()))
                # Control for the resolution of the clock, with perfect poses
                # sampled at the identical primary-camera ticks.
                ideal=[t[f].tolist() for _,f in wave_crossings(arm[t,0],arm[t,1]>0) if f]
                exact_structure=[len(f) for f in ideal]==[len(f) for f in ref]
                row['sampled_truth']=dict(cycles=sum(len(f)//2 for f in ideal),crossing_ticks=ideal,
                    correct=sum(len(f)//2 for f in ideal)==count,mean_wait_ms=0.,
                    all_crossings_within_80ms=exact_structure and all(abs(i-j)<=4 for g,r in zip(ideal,ref) for i,j in zip(g,r)))
                for mode in ('nearest','interpolated','sampled_truth'):
                    entry=row[mode]
                    groups=entry['crossing_ticks']
                    same=[len(g) for g in groups]==[len(r) for r in ref]
                    # Diagnostic: does the true crossing occur inside the last
                    # observed sampling interval ending at the predicted one?
                    entry['truth_in_sample_intervals']=same and all(i>t[0] and i-step<=j<=i
                        for group,reference in zip(groups,ref) for i,j in zip(group,reference))
                trials_at_rate.append(row)
        hz=str(50//step)
        schedules[name][hz]=trials_at_rate
        summary[name][hz]={mode:dict(schedules=len(trials_at_rate),
            correct_counts=sum(r[mode]['correct'] for r in trials_at_rate),
            truth_in_sample_intervals=sum(r[mode]['truth_in_sample_intervals'] for r in trials_at_rate),
            aligned=sum(r[mode]['all_crossings_within_80ms'] for r in trials_at_rate),
            observed_counts=sorted({r[mode]['cycles'] for r in trials_at_rate}),
            mean_wait_ms=float(np.mean([r[mode]['mean_wait_ms'] for r in trials_at_rate])))
            for mode in ('nearest','interpolated','sampled_truth')}
(here/'wave-phase-schedules.json').write_text(json.dumps(schedules,separators=(',',':'))+'\n')
(here/'wave-phase-results.json').write_text(json.dumps(dict(
    assumptions='Exact sample timestamps, source frames 20 ms apart, fixed known cameras, no loss or transmission delay. Common coverage without extrapolation. All phase combinations on the 50 Hz grid.',
    cases=summary),indent=2)+'\n')
