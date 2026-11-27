"""Score the exact two-wave prompt on two resized rigs and publish its native Blender views."""
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from body_size import baseline_equivalent_pose, target_reach_metrics
from run_standing_suite import measure, wave_crossings

root=Path(__file__).resolve().parent
source=root/'right-wave'
site=root.parent/'site/6'
generation=json.loads((source/'generation.json').read_text())
target_sha=hashlib.sha256((source/'motion.npz').read_bytes()).hexdigest()
rows=[]
panels=[]
events=[]
name='Two-wave damping trial on longer-thigh and longer-torso dancers'
for damping in (450,550,700):
    paths=sorted(source.glob(f'*d{damping}-arm-gravity-body*torso*-scaled-gains-reach-aware-ankles'))
    assert len(paths)==2
    for folder in paths:
        config=json.loads((folder/'report.json').read_text())
        assert config['target_sha256']==target_sha
        with np.load(folder/'motion.npz') as archive:
            times=archive['time_s']
            pose=archive['positions_y_up']
            loads=archive['ground_normal_N_left_right_other']
        norm=baseline_equivalent_pose(pose,config['body_scale'],config['arm_ratio'])
        score=measure('right-wave',norm)
        supported=(loads[:,:2].sum(axis=1)>0)&(loads[:,2]==0)
        scale=config['body_scale']
        build='Longer thighs' if scale<1 else 'Longer torso'
        row=dict(build=build,body_scale=scale,trial=folder.name,damping=damping,
                 supported_samples=int(supported.sum()),frames=len(times),normalized_screen=score,
                 physical_pelvis_xy_span_m=np.ptp(pose[:,0,[0,2]],axis=0).tolist(),
                 right_wrist_path_error_m=config['reach']['mean_wrist_error_m'][1],
                 right_wrist_error_arm_lengths=config['reach']['mean_wrist_error_arm_lengths'][1],
                 rig_sha256=config['rig_sha256'])
        rows.append(row)
        if damping!=700: continue
        lateral=norm[0,2]-norm[0,1]
        lateral[1]=0
        lateral/=np.linalg.norm(lateral)
        crossings=wave_crossings((norm[:,21]-norm[:,17])@lateral,norm[:,21,1]>norm[:,19,1])
        [(start,edges)]=[(a,b) for a,b in crossings if b]
        assert len(edges)==4 and supported.all() and score['in_place']
        cal=json.loads((folder/'blender-views/calibration-and-joints.json').read_text())
        np.testing.assert_array_equal(cal['time_s'],times)
        row['blender_projection_error_px']={view:c['max_projection_error_px'] for view,c in cal['views'].items()}
        for view in ('front','oblique'):
            frames=sorted((folder/'blender-views'/view).glob('frame-*.png'))
            assert len(frames)==len(times)
            panels.append((build,view,frames))
        row['half_excursion_simulation_times_s']=times[edges].tolist()
        target=np.load(source/'motion.npz')['positions_y_up']
        interval=slice(edges[1],edges[3]+1)
        second=target_reach_metrics(target,pose[interval],np.arange(len(target))/generation['fps'],times[interval])
        row['second_wave_right_wrist_mean_error_m']=second['mean_wrist_error_m'][1]
        events.append(dict(id=f'wave-proportions-{scale}',session=name,video='proportioned-wave.mp4',
                           label=f'{build} · second wave and wrist tracking error',start_s=edges[1]/50,end_s=edges[3]/50,
                           note='Four alternating half excursions in total. Video time zero is the first 50 Hz physics sample. '
                           'The cited interval covers excursions three and four.',second_wave_mean_shoulder_relative_right_wrist_error_cm=round(100*row['second_wave_right_wrist_mean_error_m'],1),
                           whole_clip_mean_right_wrist_error_cm=round(100*row['right_wrist_path_error_m'],1),
                           supported_samples=row['supported_samples'],frames=len(times),normalized_pelvis_span_m=score['range_m']))
report=dict(prompt=generation['prompt'],seed=generation['seed'],source_sha256=target_sha,
            source_screen=measure('right-wave',np.load(source/'motion.npz')['positions_y_up']),trials=rows)
(site/'proportioned-wave.json').write_text(json.dumps(report,indent=2)+'\n')
catalog=json.loads((site/'events.json').read_text())
catalog['events']=[e for e in catalog['events'] if e.get('session')!=name]+events
(site/'events.json').write_text(json.dumps(catalog,indent=2)+'\n')
video=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','640x688','-r','50',
                        '-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(site/'proportioned-wave.mp4')],stdin=subprocess.PIPE)
for i in range(len(times)):
    frame=Image.new('RGB',(640,688))
    draw=ImageDraw.Draw(frame)
    for j,(build,view,paths) in enumerate(panels):
        x,y=(j//2)*320,(j%2)*344
        draw.text((x+6,y+4),f'{build} | {view} | {times[i]:.2f} s',fill='white')
        with Image.open(paths[i]) as im: frame.paste(im.convert('RGB'),(x,y+24))
    video.stdin.write(frame.tobytes())
video.stdin.close()
assert video.wait()==0
