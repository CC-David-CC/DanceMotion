"""Render and verify the physically admitted three-rig DiP balance clips as one development family."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from fcntl import flock, LOCK_EX
import json
from pathlib import Path
import shlex
import subprocess

import numpy as np

from dart_capture import prepare
from dart_refined_capture import CHECKOUT, REPO, BASE, RENDER, INDEX
from dart_surface_fit_check import check as surfaces
from dip_guided_balance import read
from dip_sole_check import check as check_shoes
from omni_alignment import HERE
from omni_replay_guides import digest


def remote(args):
    subprocess.run(['ssh','-o','BatchMode=yes','llm-60',f'cd {CHECKOUT} && '+shlex.join([str(a) for a in args])],check=True)


def movie_args(folder):
    names=['Fixed','Side','Moving','Handheld']
    args=['ffmpeg','-v','error','-y','-filter_complex_threads','1']
    filters=[]
    for i,name in enumerate(names):
        args.extend(['-threads','1','-framerate','50','-i',str(folder/'studio'/'50hz'/name/'%04d.png')])
        filters.append(f"[{i}:v]drawtext=text={name}:fontsize=16:x=8:y=8:fontcolor=white:box=1:boxcolor=black@0.6[v{i}]")
    filters.append('[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0[v]')
    return args+['-filter_complex',';'.join(filters),'-map','[v]','-c:v','libx264','-threads','2','-crf','18','-pix_fmt','yuv420p',
                 '-movflags','+faststart',str(folder/'four-views.mp4')]


def capture(job,*,in_place=False):
    bank,row=job
    n=row['native']
    trial=HERE/n['trial']
    assert n['original_pass'] and digest(trial/'native-poses.npz')==n['native_trajectory_sha256']
    folder=bank/'development-captures'/Path(n['source']).name/n['build']
    if not (folder/'motion-check.json').exists():
        prepare(trial,folder)
    meta=read(folder/'motion-check.json')
    assert meta['controller_trial']==n['trial'] and meta['physics']['plan_sha256']==n['plan_sha256']
    assert meta['admission']['geometry_sha256']==digest(folder/'geometry.npz')
    for name in ('trajectory.npz','native-poses.npz','plan.npz'):
        assert digest(trial/name)==digest(folder/name)
    shoe=check_shoes(folder)
    surface=surfaces(folder)
    for key in ('min_hand_extension_past_physical_hand_along_wrist_to_fingertip_m','max_hand_extension_past_physical_hand_along_wrist_to_fingertip_m'):
        if max(map(abs,surface[key]))>=.01:
            raise ValueError(f'Visible hand reach differs from physical rig {folder}')
    relative=folder.relative_to(REPO)
    location=f'llm-60:{CHECKOUT}/{relative}/'
    needs_pack=not (folder/'inventory.json').exists() or not (folder/'training.npz').exists()
    if in_place:
        if needs_pack:
            subprocess.run(['bash',RENDER,relative, '261140052','sampled-eight'],cwd=REPO,check=True)
            subprocess.run(['.venv/bin/python',INDEX,relative],cwd=REPO,check=True)
        if not (folder/'four-views.mp4').exists():
            subprocess.run(movie_args(folder),check=True)
    elif needs_pack:
        inputs=['actuated_model.xml','controller-report.json','generation.json','generator-manifest.json','geometry.npz','motion-check.json',
                'motion.npz','native-poses.npz','plan.npz','trajectory.npz','shoe-clearance.json','shoe-clearance.npz']
        subprocess.run(['rsync','-a','--mkpath',*[str(folder/f) for f in inputs],location],check=True)
        remote(['bash',RENDER,relative,261140052,'sampled-eight'])
        remote(['.venv/bin/python',INDEX,relative])
        subprocess.run(['rsync','-a','--include=*/','--include=inventory.json','--include=training.npz','--include=view-quality.json',
                        '--include=capture-check.json','--include=joint-view-labels.npz','--exclude=*','--prune-empty-dirs',location,str(folder)+'/'],check=True)
    if not (folder/'four-views.mp4').exists():
        remote(movie_args(relative))
        subprocess.run(['rsync','-a',location+'four-views.mp4',str(folder)+'/'],check=True)
    video=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
                    'stream=nb_frames,r_frame_rate,width,height','-of','json',str(folder/'four-views.mp4')]))['streams'][0]
    assert video['r_frame_rate']=='50/1' and (video['width'],video['height'])==(768,576)
    inventory=read(folder/'inventory.json')
    assert inventory['pack_sha256']==digest(folder/'training.npz') and inventory['source_sha256']==n['original_sha256']
    assert inventory['controller_trial']==n['trial'] and inventory['rig_sha256']==n['physics_sha256']
    with np.load(folder/'training.npz') as pack,np.load(trial/'trajectory.npz') as trace:
        np.testing.assert_array_equal(pack['xyz'],trace['actual'])
        np.testing.assert_array_equal(pack['time_s'],trace['time_s'])
        moving=np.max(np.abs(pack['cv']-pack['cv'][:,:1]),axis=(1,3,4))>1e-5
        np.testing.assert_array_equal(moving[0],moving[1])
        nframes=len(trace['time_s'])
        assert int(video['nb_frames'])==nframes and inventory['images']==2*8*nframes
    return dict(clip=Path(n['source']).name,build=n['build'],trial=n['trial'],native_sha256=n['native_trajectory_sha256'],
                inventory=str((folder/'inventory.json').relative_to(HERE)),images=inventory['images'],frames=nframes,
                fixed=[c for c,m in zip(inventory['cameras'],moving[0]) if not m],
                moving=[c for c,m in zip(inventory['cameras'],moving[0]) if m],
                video=str((folder/'four-views.mp4').relative_to(HERE)),video_sha256=digest(folder/'four-views.mp4'),
                shoes=shoe['shoes'],head=meta['head_surface'],hands=surface,split_group=inventory['split_group'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('comparison',type=Path)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--in-place',action='store_true',help='Use this checkout for Blender, images and verification')
    p.add_argument('--select',nargs=2,metavar=('CLIP','BUILD'),help='Capture one admitted execution from a partially qualified family')
    a=p.parse_args()
    bank=a.comparison.resolve().parents[1]
    qualified=[r for r in read(a.comparison) if r['native']['original_pass']]
    jobs=[]
    for clip in sorted({r['native']['source'] for r in qualified}):
        group=[r for r in qualified if r['native']['source']==clip]
        if a.select:
            jobs.extend((bank,r) for r in group if [Path(clip).name,r['build']]==a.select)
        elif {r['build'] for r in group}=={'mri-small','mri-baseline','mri-large'}:
            jobs.extend((bank,r) for r in group)
    if not jobs:
        raise ValueError('No qualifying execution for the requested selection')
    if not a.in_place:
        subprocess.run(['rsync','-a',str(REPO/INDEX),f'llm-60:{CHECKOUT}/{INDEX}'],check=True)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        from functools import partial
        rows=list(pool.map(partial(capture,in_place=a.in_place),jobs))
    file=bank/'development-captures/inventory.json'
    with file.with_suffix('.lock').open('a') as lock:
        flock(lock,LOCK_EX)
        indexed={(r['clip'],r['build']):r for r in read(file)['rows']} if file.exists() else {}
        for r in rows:
            key=(r['clip'],r['build'])
            if key in indexed and indexed[key]['native_sha256']!=r['native_sha256']:
                raise ValueError(f'A different physical execution already occupies {key}')
            indexed[key]=r
        rows=list(indexed.values())
        assert len({r['split_group'] for r in rows})==1
        result=dict(development_only=True,guide_families=1,clips=len({r['clip'] for r in rows}),images=sum(r['images'] for r in rows),rows=rows)
        temp=file.with_suffix('.tmp')
        temp.write_text(json.dumps(result,indent=2)+'\n')
        temp.replace(file)
    print(result['clips'],result['images'])
