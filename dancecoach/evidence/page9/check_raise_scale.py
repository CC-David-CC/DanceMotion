"""Measure scale sensitivity on one reference-counted performance with fixed timing."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import requests

here = Path(__file__).resolve().parent
root = here.parents[1]
sys.path.insert(0, str(root))
from live_room import completed_raises

clip = root / 'fixtures/jumping-jacks/Jumping_jacks_and_burpees.webm'
reference = json.loads(clip.with_name('source.json').read_text())
assert hashlib.sha1(clip.read_bytes()).hexdigest() == reference['original_sha1']
api = 'https://arpa.net.ai/dancecoach/private/rooms'
http = requests.Session()
trials = []
for width in (480, 320, 160):
    folder = here / 'raise-scale' / str(width)
    folder.mkdir(exist_ok=True, parents=True)
    subprocess.run(['ffmpeg','-y','-loglevel','error','-i',str(clip),'-t','3','-vf',
                    f'fps=10,scale={width}:-1,pad=480:360:(ow-iw)/2:(oh-ih)/2',
                    '-q:v','4',str(folder/'%02d.jpg')],check=True)
    response = http.post(api, headers={'Origin':'https://arpa.net.ai'},timeout=10)
    response.raise_for_status()
    room = response.json()
    endpoint = api+'/'+room['id']
    viewer = {'Authorization':'Bearer '+room['viewer']}
    camera = {'Authorization':'Bearer '+room['cameras'][0], 'Content-Type':'image/jpeg'}
    events = []
    conversation = None
    try:
        for image in sorted(folder.glob('*.jpg')):
            http.put(endpoint+'/1',headers=camera,data=image.read_bytes(),timeout=10).raise_for_status()
            observed = http.get(endpoint+'/1',headers=viewer,params={'pose':'true'},timeout=10)
            observed.raise_for_status()
            frame = int(image.stem)
            assert int(observed.headers['X-Sequence']) == frame
            pose = json.loads(observed.headers['X-Pose'])
            assert pose['size'] == [480,360]
            events.append(dict(id=image.name,frame=frame,**pose))
        if width == 160:
            question = 'How many times did the dancer raise the left wrist in these frames?'
            response = http.post(endpoint+'/1/chat',headers=viewer,
                                 json=dict(question=question,frames=list(range(7,31))),timeout=45)
            response.raise_for_status()
            result = response.json()
            conversation = dict(question=question,answer=result['answer'],
                                cited_frames=[event['frame'] for event in result['events']])
    finally:
        http.delete(endpoint,headers=viewer,timeout=10).raise_for_status()
    assert len(events) == 30
    (folder/'observations.json').write_text(json.dumps(events,indent=2)+'\n')
    counts = {}
    for name, relative in [('image_height',False), ('arm_lengths',True)]:
        raises = completed_raises(events,arm_relative=relative)
        counts[name] = {side:[r['peak'] for r in raises if r['side']==side] for side in ('left','right')}
    trials.append(dict(content_width_px=width, single_pose_frames=sum(e['detected_up_to_two']==1 for e in events),peaks=counts,conversation=conversation))
(here/'raise-scale/results.json').write_text(json.dumps(dict(reference=reference,threshold_arm_lengths=.10,
    sample_rate_hz=10,canvas_px=[480,360],trials=trials),indent=2)+'\n')
print(json.dumps(trials))
