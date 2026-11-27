"""Attach threshold-defined wave repetitions and recovered timing to Page 6 evidence."""
import json
import sys
import numpy as np
from benchmark import root, standing
sys.path.insert(0,str(standing.parent))
from run_standing_suite import wave_crossings


def repetitions(xyz,smooth):
    lateral=xyz[0,1]-xyz[0,0]
    lateral[1]=0
    lateral/=np.linalg.norm(lateral)
    arm=xyz[:,3]-xyz[:,1]
    if smooth:
        arm=np.array([arm[max(0,i-4):i+1].mean(0) for i in range(len(arm))])
    groups=wave_crossings(arm@lateral,arm[:,1]>0)
    rows=[]
    for first,crossings in groups:
        for i in range(1,len(crossings),2):
            # Source video frame zero corresponds to the first captured state.
            after=crossings[i]+1
            rows.append((first/50,after/50))
            first=after
    return rows


def main():
    path=root/'site/6/events.json'
    record=json.loads(path.read_text())
    for seed,name in [(261125420,'short'),(261125451,'long')]:
        parent=next(e for e in record['events'] if e['id']==name+'-wave')
        trial=standing/f'candidates/right-wave-{seed}/standing-controller-50hz-d450'
        with np.load(trial/'motion.npz') as data:
            truth=repetitions(data['positions_y_up'][:,[16,17,20,21]],False)
        with np.load(trial/'stereo-patch-wave.npz') as data:
            recovered=repetitions(data['refined_y_up_m'],True)
        assert len(truth)==len(recovered)==parent['simulation_half_excursions']//2
        record['events']=[e for e in record['events'] if e.get('parent_event')!=parent['id']]
        for ordinal,((start,end),(cam_start,cam_end)) in enumerate(zip(truth,recovered),1):
            record['events'].append(dict(id=f'{name}-wave-{ordinal}',parent_event=parent['id'],
                subject=parent['subject'],session=parent['session'],video=parent['video'],
                label=f'{name.capitalize()} recording · right-hand wave {ordinal}',repetition=ordinal,
                start_s=start,end_s=end,camera_start_s=cam_start,camera_end_s=cam_end,
                method='MuJoCo interval from raised-interval start or previous completion through the second 8 cm excursion crossing. Camera times use the five-sample trailing average.'))
    path.write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':
    main()
