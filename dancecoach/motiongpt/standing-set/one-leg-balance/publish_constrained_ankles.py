"""Publish the measured controller and RGB comparison as seekable lab events."""
import json
from score import here

physics=json.loads((here/'prompted-transfer-control/scores.json').read_text())
tracking=json.loads((here/'ankle-constrained/scores.json').read_text())
site=here.parents[2]/'site/6'
events=[]
links=[]
for side in ('left','right'):
    raw,con=[r for r in physics if r['stance']==side]
    assert not raw['adapted'] and con['adapted']
    result=con['physics']
    hold=result['stance'][side]['upright_within_15deg']
    tracker,=[r for r in tracking if r['prompted_stance']==side and r['observer']=='tracked']
    assert result['motion_sha256']==tracker['realized_sha256']
    interval=hold['interval_s']
    video=f'constrained-ankles-{side}.mp4'
    records=[r for r in tracker['records'] if interval and interval[0]<=r['time_s']<=interval[1]]
    free='right' if side=='left' else 'left'
    desired=1 if free=='right' else -1
    correct=sum(r['estimate_m'] is not None and desired*r['estimate_m']>.03 for r in records)
    start,end=interval or (0,1)
    label=f'{side.capitalize()} stance with constrained MotionGPT {free} ankle lift'
    event=dict(id=f'constrained-ankles-{side}',session=label,subject='Reference-size simulated dancer',
               label=label,video=video,start_s=round(max(0,start-.02),2),end_s=round(end-.02,2),
               simulation_interval_s=interval,hold_duration_s=hold['duration_s'],requested_hold_s=2,
               generated_source_sha256=con['generated_sha256'],motion_sha256=result['motion_sha256'],
               method='Selected strongest generated free-ankle excursion, removed endpoint drift, capped at 8.5 cm and retimed to four seconds. Authored neutral torso and stance transfer. Free-root roll-ankle MuJoCo controller releases the lift after sustained load transfer.',
               measurement='Only stance sole loaded, free sole at least 3 cm above floor, stance slip at most 2 cm, pelvis within 15 degrees of upright.',
               ended_double_support=result['ended_double_support'],other_floor_load_frames=result['other_floor_load_frames'],
               RGB_observation=f'Frozen tracked detector correctly identified the requested raised foot in {correct}/{len(records)} hold samples across two calibrated views at 5 Hz.')
    events.append(event)
    links.append(f'<a href="{video}#t={event["start_s"]}">{side}-foot stance</a> ({hold["duration_s"]:.2f} s, tracker {correct}/{len(records)})')
catalog_path=site/'events.json'
catalog=json.loads(catalog_path.read_text())
catalog['events']=[e for e in catalog['events'] if e['id'] not in {n['id'] for n in events}]+events
catalog_path.write_text(json.dumps(catalog,indent=2)+'\n')
p=site/'index.html'
html=p.read_text()
begin='<!-- constrained ankle trials -->'
stop='<!-- end constrained ankle trials -->'
if begin in html:
    html=html[:html.index(begin)]+html[html.index(stop)+len(stop):]
needle='Ask the coach which ankle actually rose.</p>'
assert html.count(needle)==1
p.write_text(html.replace(needle,needle+'\n'+begin+'<p>After fitting each generated ankle lift to the rig and providing a planted stance transfer, the measured upright holds were '+ ' and '.join(links)+'. The prompt requested two seconds. Yellow crosses show camera estimates and cyan rings show simulated joints.</p>'+stop))
