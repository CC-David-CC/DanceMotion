"""Process one explicitly queued take. Run on the private storage host."""
import fcntl
import json
import math
import os
import subprocess

import takes_api as api
from live_room import completed_raises

REMOTE = """set -eu
cd ~/dm72-iteration/inference
clip=$(mktemp)
trap 'rm -f "$clip"' EXIT
cat > "$clip"
../env/bin/python infer.py "$clip" --model broad --device cuda
"""


def add_raise_record(take, rows):
    frames=[json.loads(line) for line in rows.splitlines()]
    times=[f['time_s'] for f in frames]
    pose_dir='/opt/dancecoach-live-pose'
    result=subprocess.run([pose_dir+'/env/bin/python',pose_dir+'/private_raises.py',str(api.ROOT/take)],
                          input=json.dumps(times),text=True,stdout=subprocess.PIPE,timeout=900,check=True)
    dense=json.loads(result.stdout)
    for sample in dense:
        frames[int(sample['id'])]['pose_sample'] = dict(detected=sample['pose_detected'], points=sample['points'],
            candidates=sample['candidates'])
    primary={}
    alternate={}
    for sample in dense:
        slot=sample['frame']//2
        primary.setdefault(slot,dict(sample,frame=slot))
        if sample['frame']%2 and sample['id']!=primary[slot]['id']:
            alternate[sample['frame']]=sample
    samples=list(primary.values())
    by_id={e['id']:e for e in samples}
    previous={}
    previous_shifted={}
    events=[]
    ambiguous_samples=sum(len(sample['candidates'])>1 for sample in dense)
    # Frame-local pose indices cannot link repetitions to a person across time.
    for rise in ([] if ambiguous_samples else completed_raises(samples)):
        side=rise['side']
        ordinal=1+sum(e['side']==side for e in events)
        first,peak,last=(int(rise[k]) for k in ('before','peak','returned'))
        sample=by_id[rise['peak']]
        points=sample['points']
        shoulder,wrist=(points[side+'_'+name] for name in ('shoulder','wrist'))
        height=100*(shoulder[1]-wrist[1])
        arm_rise=None
        elbow=points.get(side+'_elbow')
        if elbow is not None:
            w,h=sample['size']
            upper,forearm=(math.hypot((a[0]-b[0])*w,(a[1]-b[1])*h) for a,b in ((shoulder,elbow),(elbow,wrist)))
            if min(upper,forearm)>=2:
                arm_rise=round(height*h/(100*(upper+forearm)),3)
        delta=None if side not in previous else round(height-previous[side],2)
        # Hold the detected interval fixed, then move the 5 Hz grid by 100 ms.
        shifted_heights=[]
        for slot in range(math.ceil((times[first]-1e-6)*10),math.floor((times[last]+1e-6)*10)+1):
            if slot%2==0:
                continue
            candidate=alternate.get(slot)
            if candidate is None or not times[first]<=times[int(candidate['id'])]<=times[last]:
                shifted_heights=[]
                break
            pts=candidate['points']
            if side+'_wrist' not in pts or side+'_shoulder' not in pts:
                shifted_heights=[]
                break
            shifted_heights.append(100*(pts[side+'_shoulder'][1]-pts[side+'_wrist'][1]))
        shifted=max(shifted_heights) if len(shifted_heights)>=2 else None
        shifted_delta=None
        if shifted is not None and previous_shifted.get(side) is not None:
            shifted_delta=round(shifted-previous_shifted[side],2)
        previous[side]=height
        previous_shifted[side]=shifted
        events.append(dict(shifted_peak_percent_image_height=None if shifted is None else round(shifted,2),
                           shifted_difference_from_previous_percentage_points=shifted_delta,peak_percent_image_height=round(height,2),projected_arm_lengths_at_peak=arm_rise,
                           difference_from_previous_same_side_percentage_points=delta,id=f'{side}-raise-{ordinal}',side=side,repetition=ordinal,
                           frame=peak,time_s=times[peak],start_s=times[first],end_s=times[last]))
    frames[0]['raise_analysis']=dict(version=5,ambiguous_samples=ambiguous_samples,pose_samples=len(dense),pose_detections=sum(s['pose_detected'] for s in dense),sampling_phase_check='same detected intervals sampled 100 ms later on a second 5 Hz grid',model='mediapipe-pose-lite-v1',sampling_hz=5,samples=len(samples),
        events=events,measured={side:sum(side+'_wrist' in e['points'] and side+'_shoulder' in e['points']
                                         for e in samples) for side in ('left','right')})
    return '\n'.join(json.dumps(f,separators=(',',':')) for f in frames)+'\n'


def process_one():
    with (api.ROOT/'worker.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        with api.database() as db:
            job = db.execute("""SELECT take_id FROM analyses WHERE status IN ('running','queued')
                                ORDER BY requested_at, take_id LIMIT 1""").fetchone()
            if job is None:
                return
            take = job['take_id']
            db.execute("UPDATE analyses SET status='running' WHERE take_id=?", (take,))
        try:
            with api.database() as db:
                prior=db.execute('SELECT observations FROM analysis_results WHERE take_id=?',(take,)).fetchone()
            if prior:
                rows=prior['observations']
            else:
                with (api.ROOT/take).open('rb') as media:
                    config = os.environ.get('DANCECOACH_GPU_SSH_CONFIG')
                    ssh = ['ssh', '-F', config] if config else ['ssh']
                    result = subprocess.run([*ssh, '-o', 'BatchMode=yes', 'llm-60', REMOTE],
                                            stdin=media, stdout=subprocess.PIPE, timeout=900, check=True)
                rows = result.stdout.decode()
            previous = -1.
            if not rows.strip():
                raise ValueError('Empty observation record')
            for index, line in enumerate(rows.splitlines()):
                frame = json.loads(line)
                if frame['frame'] != index or len(frame['pixel_xy']) != 32 or not frame['time_s'] > previous:
                    raise ValueError('Invalid observation sequence')
                previous = frame['time_s']
            try:
                rows=add_raise_record(take,rows)
            except (OSError, ValueError, subprocess.SubprocessError):
                print('Supplementary wrist-raise analysis unavailable',flush=True)
            with api.database() as db:
                updated = db.execute("UPDATE analyses SET status='ready' WHERE take_id=?", (take,))
                if updated.rowcount:
                    db.execute('INSERT INTO analysis_results VALUES (?,?) ON CONFLICT(take_id) DO UPDATE SET observations=excluded.observations', (take, rows))
        except Exception:
            with api.database() as db:
                db.execute("UPDATE analyses SET status='failed' WHERE take_id=?", (take,))
            raise


if __name__ == '__main__':
    process_one()
