"""Publish interval evidence for a specific coaching request and its simulated retry."""
import json
import subprocess
import sys
from score import here

folder=here/'prompted-transfer-control/left-dwell-retry'
comparison=json.loads((folder/'comparison.json').read_text())
site=here.parents[2]/'site/6'
session='Left-foot stance generated ankle lift, original and coached duration retry'
events=[]
for key in ('original','retry'):
    item=comparison[key]
    hold=item['stance']['left']['upright_within_15deg']
    start,end=hold['interval_s']
    video='constrained-ankles-left.mp4' if key=='original' else 'constrained-left-dwell-retry.mp4'
    if key=='retry':
        trial=here.parents[1]/item['trial']
        dest=folder/'skinned-views'
        subprocess.run([sys.executable,str(here.parents[1]/'render_bend_skin.py'),'--trial',str(trial),
                        '--calibration',str(here/'balance-left-1-views/blender-views/calibration-and-joints.json'),
                        '--plain','--black-background','--frames-dir',str(dest),'--stride','1','--output',str(site/video)],check=True)
    event=dict(id=f'left-lift-duration-{key}',session=session,label=f'{key.capitalize()} upright hold on left foot',
               subject='Reference-size simulated dancer on the left foot lifting the right',video=video,
               start_s=round(start-.02,2),end_s=round(end-.02,2),simulation_interval_s=[start,end],
               request=comparison['request'],attempt=key,duration_s=hold['duration_s'],minimum_s=2,
               difference_from_goal_s=round(hold['duration_s']-2,2),
               measurement='50 Hz MuJoCo checks. Left sole alone loaded, right sole at least 3 cm clear, left stance slip at most 2 cm, pelvis within 15 degrees of upright.',
               completed_recovery=item['ended_double_support'] and item['other_floor_load_frames']==0,
               motion_sha256=item['motion_sha256'],rig_sha256=comparison['rig_sha256'])
    events.append(event)
events[1]['requested_change']='Extend the same right-foot lift until the physically measured upright hold lasts at least two seconds.'
events[1]['target_change']='0.80 seconds added at peak of same generated ankle excursion on authored transfer; same physics controller.'
events[1]['comparison_duration_change_s']=round(events[1]['duration_s']-events[0]['duration_s'],2)
path=site/'events.json'
catalog=json.loads(path.read_text())
catalog['events']=[e for e in catalog['events'] if e['id'] not in {n['id'] for n in events}]+events
path.write_text(json.dumps(catalog,indent=2)+'\n')
page=site/'index.html'
s=page.read_text()
marker='<!-- end constrained ankle trials -->'
begin='<!-- duration retry -->'
end_marker='<!-- end duration retry -->'
if begin in s:
    s=s[:s.index(begin)]+s[s.index(end_marker)+len(end_marker):]
links=[f'<a href="{e["video"]}#t={e["start_s"]},{e["end_s"]}">{e["attempt"]} ({e["duration_s"]:.2f} s)</a>' for e in events]
s=s.replace(marker,marker+begin+'<p>Could the dancer hold the right foot up for two seconds on the same left stance? Compare the '+links[0]+' and the '+links[1]+'. Ask the coach whether the requested change happened.</p>'+end_marker)
page.write_text(s)
