"""Publish measured right-raise evidence for the motion-laboratory chat."""
import json

from hold_timing import BANK, compare
from hold_sampling import audit as sample_holds

seed = 2611252102
folder = BANK / f'clearance-{seed}'
stats = compare(folder, 'right')
record_path = BANK.parents[2] / 'site/6/events.json'
record = json.loads(record_path.read_text())
session = f'right-raise-hold-{seed}'
events = [e for e in record['events'] if e['session'] != session]
# The rendered movie starts at the first common source tick, performance time 0.05 s.
offset = 0.05
target = stats['target_spans_s']
replay = stats['replay_spans_s']
entries = [
    ('comparison', 'Total right wrist pause time in the MotionGPT target and MuJoCo replay',
     min(target[0][0], replay[0][0]), max(target[-1][1], replay[-1][1]), stats),
    ('gap', 'Brief movement splitting the generated right wrist hold while simulation keeps holding',
     target[0][1], target[1][0], dict(target_above_hold_speed=True, replay_continued_holding=True)),
    ('sampling', 'Could phone snapshot cadence resolve the split right wrist hold?',
     target[0][1], target[1][0], dict(
         source='Exact 3D target joints subsampled before wrist-speed measurement; no camera or RGB model tested',
         conclusion='At 5 Hz every tested native-frame offset merged the two holds. The brief interruption cannot be confirmed from this sampled measurement.',
         per_phase=sample_holds(folder))),
]
for key, label, start, end, measurements in entries:
    events.append(dict(id=f'{session}-{key}', session=session, label=label, subject='dancer_001',
                       video='right-raise-hold.mp4', start_s=round(start-offset, 3),
                       end_s=round(end-offset, 3), performance_interval_s=[start,end],
                       video_zero_performance_s=offset, measurements=measurements,
                       method='Shoulder-relative anatomical right wrist measured on the common 20 Hz source clock. Hold requires height >=0.1 arm lengths and speed <=0.25 arm lengths/s for >=0.2 s. Span timings in measurements are performance seconds.',
                       scope='One generated right raise and its actuated replay; reference joint trajectories.'))
record['events'] = events
record_path.write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n')
