"""Render measured skeletons and sole loads for the matched damping comparison."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from body_size import baseline_equivalent_pose
from run_standing_suite import wave_crossings
from score_proportioned_basics import builds

root=Path(__file__).resolve().parent
site=root.parent/'site/6'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--report',default='proportioned-basics',choices=['proportioned-basics','proportioned-basics-d675','proportioned-basics-d675-transfer','com-ankle-basics','arm-reference-basics'])
stem=parser.parse_args().report
com_test=stem=='com-ankle-basics'
setting='ankle_reference' if com_test else 'damping'
if com_test:
    rows=json.loads((root/'standing-set'/(stem+'.json')).read_text())
    report=dict(sources=list(dict.fromkeys(r['skill'] for r in rows)),trials=[
        dict(**r,ankle_reference='Whole-body COM' if r['com_ankles'] else 'Pelvis',
             trial=str(Path(r['trajectory']).parent),frames=r['ticks'],movement=r['realized']) for r in rows])
elif stem=='arm-reference-basics':
    setting='arm_reference'
    rows=json.loads((root/'standing-set/clearance-bank/arm-reference-results.json').read_text())
    trials=[dict(r[key],arm_reference=key.capitalize()) for r in rows if r['group']=='development' for key in ('chest','world')]
    report=dict(sources=list(dict.fromkeys(r['skill'] for r in trials)),trials=trials)
else:
    report=json.loads((site/(stem+'.json')).read_text())
settings=sorted({row[setting] for row in report['trials']})
height=28+354*len(settings)
calibration=next((root/'right-wave').glob('*d700*torso*/blender-views/calibration-and-joints.json'))
camera=json.loads(calibration.read_text())['views']['front']
matrix=np.asarray(camera['projection'])@np.asarray(camera['world_to_camera'])
chains=((10,7,4,1,0,2,5,8,11),(0,3,6,9,12,15),(9,16,18,20),(9,17,19,21))
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
name='Five basic skills on longer thighs and longer torso at two damping settings'
if com_test:
    name='Five basic motions with pelvis and whole-body center-of-mass ankle feedback'
elif setting=='arm_reference':
    name='Five motions with chest-relative versus world-space arm tracking under identical balance settings'
elif len(settings)==1:
    name='675 damping basic skills development trials on two proportioned builds' if 'transfer' not in stem else '675 damping transfer to distinct bank stand and wave'
events=[]
elapsed=0
video=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'640x{height}','-r','50',
                        '-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',
                        str(site/(stem+'.mp4'))],stdin=subprocess.PIPE)
for skill in report['sources']:
    panels=[]
    summaries=[]
    for row in report['trials']:
        if row['skill']!=skill: continue
        with np.load(root/row['trial']/'motion.npz') as motion:
            world=motion['positions_y_up'][:,:,[0,2,1]]*[1,-1,1]
            clip=world@matrix[:,:3].T+matrix[:,3]
            pixels=np.rint((1+clip[:,:,:2]/clip[:,:,3,None]*[1,-1])*160).astype(int)
            loads=motion['ground_normal_N_left_right_other']
            crossings=[]
            if setting=='arm_reference' and skill=='right-wave':
                scale,arm,*_=builds[row['build']]
                pose=baseline_equivalent_pose(motion['positions_y_up'],scale,arm)
                lateral=pose[0,2]-pose[0,1]
                lateral[1]=0
                lateral/=np.linalg.norm(lateral)
                outward=(pose[:,21]-pose[:,17])@lateral
                runs=wave_crossings(outward,pose[:,21,1]>pose[:,19,1])
                assert [len(frames) for _,frames in runs]==row['movement']['half_excursions']
                crossings=[i for _,frames in runs for i in frames]
                if len(crossings)==5:
                    fourth,fifth=crossings[-2:]
                    taller=row['build']=='longer torso'
                    events.append(dict(id=stem+'-extra-wave-'+('tall' if taller else 'short'),session=name+(' · taller dancer' if taller else ' · smaller dancer'),
                        label=('Taller' if taller else 'Smaller')+' dancer · extra fifth half-sweep with world-space arm targets',
                        video=stem+'.mp4',start_s=(elapsed+fourth)/50,end_s=(elapsed+fifth+1)/50,
                        panel='bottom right' if taller else 'bottom left',arm='right',expected_half_sweeps=4,
                        observed_half_sweeps=5,threshold='0.08 m baseline-equivalent lateral wrist excursion, raised wrist above elbow',
                        crossing_times_within_wave_s=[(i+1)/50 for i in crossings],
                        support_samples=row['sole_only_frames'],total_samples=row['frames'],
                        support_observation='Upright throughout' if row['sole_only_frames']==row['frames'] else 'Interrupted sole support',
                        in_place=row['movement']['in_place'],horizontal_pelvis_span_m=row['movement']['range_m'],
                        in_place_limit_m=0.15))
        panels.append((row,pixels,loads,crossings))
        support_key='sole_support_all' if com_test else 'sole_only_frames'
        summaries.append({k:row[k] for k in ('build',setting,'passed',support_key,'frames','first_support_failure_s')} |
                         dict(action_pass=row['movement']['action_pass'],in_place=row['movement']['in_place']))
        if crossings:
            summaries[-1].update(observed_half_sweeps=len(crossings),required_half_sweeps=4,
                                 horizontal_pelvis_span_m=row['movement']['range_m'],in_place_limit_m=0.15,
                                 dancer='taller' if row['build']=='longer torso' else 'smaller',
                                 support_observation=('Upright with continuous sole support throughout. The travel screen measures horizontal movement.'
                                                      if row['sole_only_frames']==row['frames'] else 'Sole-only support was interrupted.'))
    assert len(panels)==2*len(settings) and len({len(pixels) for _,pixels,_,_ in panels})==1
    length=len(panels[0][1])
    for i in range(length):
        image=Image.new('RGB',(640,height),'#10191f')
        draw=ImageDraw.Draw(image)
        draw.text((8,4),f'{skill}   |   {(i+1)/50:.2f} s',font=font,fill='white')
        for row,pixels,loads,crossings in panels:
            x=0 if row['build']=='longer thighs' else 320
            y=28+354*settings.index(row[setting])
            points=pixels[i]+[x,y+8]
            for chain in chains:
                draw.line([tuple(points[j]) for j in chain],fill='#ffb467' if chain[-1]==21 else '#8dd9d2',width=4)
            draw.text((x+8,y),f"{row['build']}  |  {row[setting]}"+(' N·s/m' if setting=='damping' else ''),font=font,fill='white')
            if crossings:
                count=sum(frame<=i for frame in crossings)
                draw.text((x+8,y+22),f'Right wrist: {count} / 4 half-sweeps',font=font,fill='#ffb467')
            left,right,other=loads[i]
            draw.text((x+8,y+320),f'Soles {left+right:.0f} N   Other {other:.0f} N',font=font,
                      fill='white' if left+right>0 and other==0 else '#ffae69')
        video.stdin.write(image.tobytes())
    events.append(dict(id=stem+'-'+skill,session=name,label=skill+' · both builds · '+(setting.replace('_',' ')+' ')+', '.join(map(str,settings)),
                       start_s=elapsed/50,end_s=(elapsed+length)/50,video=stem+'.mp4',trials=summaries))
    if setting=='arm_reference' and skill=='right-wave':
        entire=events.pop()
        for build,dancer in [('longer torso','taller dancer'),('longer thighs','smaller dancer')]:
            events.append(dict(entire,id=entire['id']+'-'+build.replace(' ','-'),
                               session=name+' · '+dancer,label=dancer+' right wave with chest-relative and world-space targets',
                               trials=[t for t in summaries if t['build']==build]))
    elapsed+=length
video.stdin.close()
assert video.wait()==0
catalog=json.loads((site/'events.json').read_text())
catalog['events']=[e for e in catalog['events'] if e.get('session') not in {name,name+' · taller dancer',name+' · smaller dancer'}]+events
if stem=='arm-reference-basics' and (root/'standing-set/open-arms-sole-clearance.json').exists():
    from index_sole_clearance import add_clearance
    add_clearance(catalog)
(site/'events.json').write_text(json.dumps(catalog,indent=2)+'\n')
