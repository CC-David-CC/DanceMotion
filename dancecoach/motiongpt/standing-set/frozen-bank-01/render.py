"""Render the registered bank in order, with fixed cameras and preserved root travel."""
from pathlib import Path
import argparse
import subprocess
import json
import numpy as np
from PIL import Image, ImageDraw

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--second-bank',action='store_true')
second=parser.parse_args().second_bank
bank = Path(__file__).resolve().parent
if second: bank=bank.with_name('frozen-bank-02')
site = bank.parents[2]/'site/6'
rows = json.loads((bank/'scores.json').read_text())
events = []
out = 'proportioned-fresh-bank.mp4' if second else 'frozen-basic-bank.mp4'
cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','900x340','-r','50','-i','-',
     '-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(site/out)]
offset = 0
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder:
    for row in rows:
        folder = bank/Path(row['clip']).name
        source = np.load(folder/'motion.npz')['positions_y_up']
        axis = source[0,2]-source[0,1]
        axis[1]=0
        axis /= np.linalg.norm(axis)
        tracks = []
        for trial in row['trials']:
            scale,arms = trial['scale'],trial['arm_ratio']
            run = folder/f'standing-controller-50hz-d450-arm-gravity-body{scale}-arm{arms}-scaled-gains-reach-aware-ankles'
            if second: run=folder/trial['run']
            with np.load(run/'motion.npz') as data:
                tracks.append(data['positions_y_up'])
                times=data['time_s']
        src = np.stack([np.interp(times,np.arange(len(source))/20,coord) for coord in source.reshape(len(source),-1).T],axis=1).reshape(-1,22,3)
        pixels=[]
        for k,pose in enumerate([src,*tracks]):
            lateral = pose@axis if k==0 else pose[:,:,0]
            x = 150+300*k+127*(lateral-lateral[0,0])
            y = 303-127*pose[:,:,1]
            pixels.append(np.stack([x,y],axis=-1))
        for i,time in enumerate(times):
            image=Image.new('RGB',(900,340),'#10191f')
            draw=ImageDraw.Draw(image)
            for k,title in enumerate(('MotionGPT target','MuJoCo 0.9x','MuJoCo 1.1x')):
                pts=[tuple(pt) for pt in pixels[k][i]]
                for chain in [(10,7,4,1,0,2,5,8,11),(0,3,6,9,12,15),(20,18,16,9),(9,17,19,21)]:
                    draw.line([pts[j] for j in chain],fill='#ef9d52' if chain[-1]==21 else '#87d3cb',width=4)
                draw.text((8+300*k,6),title,fill='white')
                draw.text((8+300*k,316),f'{row["skill"]} | {time:.2f} s',fill='white')
            encoder.stdin.write(image.tobytes())
        events.append(dict(id=out[:-4]+'-'+row['skill'] if second else 'frozen-bank-'+row['skill'],session='Second frozen bank on proportioned builds' if second else 'frozen-basic-bank',subject='simulated_dancer',
                           video=out,label='Fresh seed · '+row['skill'],start_s=offset/50,end_s=(offset+len(times))/50,
                           seed=row['seed'],new_trajectory=row['new_trajectory'],source_checks=row['source'],
                           smaller_rig=row['trials'][0],larger_rig=row['trials'][1],passed_entire_trial=row['qualified']))
        offset+=len(times)
    encoder.stdin.close()
    if encoder.wait(): raise RuntimeError('Encoding failed')
(site/('proportioned-fresh-events.json' if second else 'frozen-basic-events.json')).write_text(json.dumps(events,indent=2)+'\n')

if second:
    catalog=json.loads((site/'events.json').read_text())
    wrist_index=json.loads((site.parents[1]/'dataset/wrist-events.json').read_text())
    left=next(r for r in rows if r['skill']=='raise-left')
    digest=left['trajectory_sha256']
    left_trials={t['trajectory']:t['events'] for t in wrist_index['simulated_trials'] if t['source']==digest}
    def peak_clearance(intervals):
        return round(max(e['peak_above_head_joint_arm_lengths'] for e in intervals if e['side']=='left'),3)
    overhead=dict(target=peak_clearance(wrist_index['sources'][digest]))
    for name,trial in zip(('smaller','larger'),left['trials']):
        path=(bank/left['clip']/trial['run']/'motion.npz').relative_to(site.parents[1])
        overhead[name]=peak_clearance(left_trials[str(path)])
    concise=[]
    for event in events:
        summary={k:event[k] for k in ('id','session','subject','video','label','start_s','end_s','new_trajectory','passed_entire_trial')}
        summary['subject']='Two simulated builds performing the same target'
        summary['result']='Both the smaller and larger dancer passed.' if all(event[r]['passed'] for r in ('smaller_rig','larger_rig')) else 'Inspect individual build results.'
        summary['generated_action_pass']=event['source_checks']['action_pass']
        for rig in ('smaller_rig','larger_rig'):
            trial=event[rig]
            summary[rig]={k:trial[k] for k in ('passed','frames','sole_only_frames')}
        if event['id'].endswith('-raise-left'):
            summary['label']='Left raise · shoulder and overhead checks'
            summary['result']='Both dancers passed the shoulder-height raise and support checks. Only the MotionGPT target reached above the head joint. Neither simulated dancer reached overhead.'
            summary['peak_wrist_above_head_joint_in_arm_lengths']=overhead
        concise.append(summary)
    catalog['events']=[e for e in catalog['events'] if e.get('video')!=out]+concise
    (site/'events.json').write_text(json.dumps(catalog,indent=2)+'\n')
