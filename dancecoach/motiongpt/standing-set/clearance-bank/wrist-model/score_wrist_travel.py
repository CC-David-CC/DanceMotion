"""Evaluate depth and camera-axis travel on frozen direct and short-history wrist measurements."""
import json
import numpy as np
from paired_arm import bank, cameras, here, read
import wave_views as wave

# A closer/farther claim compares endpoints 200 ms apart and requires a 5 cm change.
ticks_apart = 10
travel_threshold_cm = 5
frozen = read(here/'tracked-wrists-frozen.json')
reports = {}
for name,rows in frozen.items():
    if name=='wave':
        trial = bank.parents[1]/read(wave.folder/'stereo-verification.json')['trial']
        with np.load(trial/'motion.npz') as motion:
            wrist = motion['positions_y_up'][:,21,[0,2,1]].copy()
        wrist[:,1] *= -1
        extrinsic = wave.extrinsics[0]
    else:
        window,clip = name.split('/')
        folder = bank/'reserved-raises'/window
        with np.load(folder/clip/'capture/mesh.npz') as mesh:
            wrist = mesh['xyz'][:,0,20+int(clip.endswith('3102'))]
        extrinsic = cameras(folder,clip)['front',0][1]
    depth = 100*(wrist@extrinsic[2,:3]+extrinsic[2,3])
    by_tick = {r['tick']:r for r in rows}
    counts = {}
    for mode in ('direct','with_history'):
        errs,partial = [], []
        matrix = np.zeros((3,3),int)
        median_matrix = np.zeros((3,3),int)
        possible = 0
        for r in rows:
            t = r['tick']
            def available(row):
                return row['depth_cm'] is not None and (mode=='with_history' or row['depth_source']=='direct')
            if available(r):
                err = abs(r['depth_cm']-depth[t])
                errs.append(err)
                if r['value' if mode=='with_history' else 'baseline'] is None:
                    partial.append(err)
            previous = by_tick.get(t-ticks_apart)
            if previous is None:
                continue
            possible += 1
            if not (available(previous) and available(r)):
                continue
            def category(change):
                return 0 if change<=-travel_threshold_cm else 2 if change>=travel_threshold_cm else 1
            actual = category(depth[t]-depth[t-ticks_apart])
            matrix[actual,category(r['depth_cm']-previous['depth_cm'])] += 1
            # Keep the same endpoint truth and require a measurement at each endpoint.
            medians = []
            for end in (t-ticks_apart,t):
                recent = [by_tick[i]['depth_cm'] for i in range(end-4,end+1)
                          if i in by_tick and available(by_tick[i])]
                if len(recent)>=3:
                    medians.append(np.median(recent))
            if len(medians)==2:
                median_matrix[actual,category(medians[1]-medians[0])] += 1
        counts[mode] = dict(frames=len(rows),returned=len(errs),within_10cm=int(sum(e<=10 for e in errs)),
                            without_arm=len(partial),without_arm_within_10cm=int(sum(e<=10 for e in partial)),
                            possible_intervals=possible,truth_rows_predicted_columns=matrix.tolist(),
                            trailing_median_matrix=median_matrix.tolist())
    reports[name]=counts
out = dict(duration_ms=200,threshold_cm=travel_threshold_cm,categories=['closer','below threshold','farther'],reports=reports)
(here/'tracked-wrist-travel.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(reports))
