"""Attach native load intervals, first-hit shoe labels and synchronized views to each admitted take."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

from dart_refined_capture import BASE, CHECKOUT, HERE, REPO, digest, read
from dip_capture_matrix import remote

CAMERAS = ['Fixed', 'Side', 'RearDiagonal', 'Moving', 'LowDolly', 'HighPan', 'Handheld', 'WideOrbit']


def movie_args(folder, output):
    args = ['ffmpeg', '-v', 'error', '-y', '-filter_complex_threads', '1']
    filters = []
    for i, name in enumerate(CAMERAS):
        args.extend(['-threads', '1', '-framerate', '50', '-i', folder/'50hz'/name/'%04d.png'])
        filters.append(f'[{i}:v]drawtext=text={name}:fontsize=14:x=6:y=6:fontcolor=white:box=1:boxcolor=black@0.65[v{i}]')
    layout = '|'.join(f'{i%4*384}_{i//4*288}' for i in range(8))
    filters.append(''.join(f'[v{i}]' for i in range(8)) + f'xstack=inputs=8:layout={layout}[v]')
    return args + ['-filter_complex', ';'.join(filters), '-map', '[v]', '-c:v', 'libx264', '-threads', '2',
                   '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', output]


def review(job,*,in_place=False):
    row, budget = job
    native = row['native']
    bank = HERE/Path(native['source']).parts[0]
    root = bank/'development-captures'
    clip = Path(native['source']).name
    folder = root/clip/native['build']
    relative = folder.relative_to(REPO)
    location = f'llm-60:{CHECKOUT}/{relative}/'
    inv = read(folder/'inventory.json')
    assert inv['controller_trial'] == budget['trial'] == native['trial']
    assert digest(folder/'native-poses.npz') == budget['native_sha256'] == native['native_trajectory_sha256']
    loads = folder/'camera-intervals.npz'
    shutil.copyfile(HERE/budget['camera_intervals']['file'], loads)
    assert digest(loads) == budget['camera_intervals']['sha256']
    def execute(command):
        if in_place:
            subprocess.run(command,cwd=REPO,check=True)
        else:
            remote(command)
    if not in_place:
        subprocess.run(['rsync','-a',str(loads),location],check=True)
    execute(['env','OPENBLAS_NUM_THREADS=1','PYTHONPATH=.venv/lib/python3.14/site-packages','blender','-b',
             '--python-use-system-env','-t','2','--python-exit-code','1','-P',BASE/'dart_wrist_surface.py','--','--shoes',relative])
    if not in_place:
        subprocess.run(['rsync','-a',location+'shoe-surfaces.json',str(folder)+'/'],check=True)
    labels = read(folder/'shoe-surfaces.json')
    assert labels['geometry_sha256'] == digest(folder/'geometry.npz')
    start, stop = native['upright_clear_hold_s']
    with np.load(folder/'shoe-clearance.npz') as heights:
        differences = (heights['skin_min_z_m'] >= .03) != (heights['collision_min_z_m'] >= .03)
        ambiguous = [dict(time_s=float(heights['time_s'][t]),side=str(heights['shoe_sides'][i]),
                          skin_mm=float(1000*heights['skin_min_z_m'][t,i]),
                          collision_mm=float(1000*heights['collision_min_z_m'][t,i]))
                     for t,i in zip(*np.where(differences))]
    rooms = {}
    for room in inv['rooms']:
        name = 'views.mp4'
        dest = folder/room
        if not (dest/name).is_file():
            execute(movie_args(relative/room,relative/room/name))
        if not in_place:
            subprocess.run(['rsync','-a',location+room+'/shoe-surfaces.npz',location+room+'/'+name,str(dest)+'/'],check=True)
        movie = dest/name
        stream = json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
                     'stream=nb_frames,width,height,r_frame_rate','-of','json',str(movie)]))['streams'][0]
        assert (stream['r_frame_rate'],stream['width'],stream['height']) == ('50/1',1536,576)
        assert labels['rooms'][room]['archive_sha256'] == digest(dest/'shoe-surfaces.npz')
        assert labels['rooms'][room]['native_labels_sha256'] == digest(dest/'joint-view-labels.npz')
        with np.load(dest/'shoe-surfaces.npz') as z, np.load(loads) as signals:
            time = z['time_s']
            np.testing.assert_array_equal(signals['time_start_s'],time[:-1])
            np.testing.assert_array_equal(signals['time_end_s'],time[1:])
            assert int(stream['nb_frames']) == len(time)
            cams = z['cameras'].tolist()
            assert set(CAMERAS) == set(cams)
            visible = z['local_weight'][((time>=start)&(time<=stop))] >= .5
            rooms[room] = dict(movie=str(movie.relative_to(root)),sha256=digest(movie),hold_landmark_times=int(visible[:,0].size),
                               any_view=int(visible.any(axis=1).sum()),
                               fixed_side=int(visible[:,[cams.index('Fixed'),cams.index('Side')]].any(axis=1).sum()),
                               individual={cam:int(visible[:,cams.index(cam)].sum()) for cam in cams})
    return dict(clip=clip,rig=native['build'],hold_s=[start,stop],peak_error_mm=10*native['max_source_error_cm'],
                camera_intervals_sha256=digest(loads),clearance_boundary_frames=ambiguous,rooms=rooms)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('comparison',type=Path)
    p.add_argument('--captured-only',action='store_true',help='Review the subset with complete indexed captures')
    p.add_argument('--in-place',action='store_true',help='Read the full-resolution captures on this host')
    args = p.parse_args()
    folder = args.comparison.resolve().parents[1]/'development-captures'
    budgets = {r['trial']:r for r in read(args.comparison.with_stem(args.comparison.stem+'-budgets'))}
    rows = [r for r in read(args.comparison) if r['native']['original_pass']]
    if args.captured_only:
        rows=[r for r in rows if (folder/Path(r['native']['source']).name/r['build']/'inventory.json').is_file()]
    if not rows:
        p.error('No qualifying captures to review')
    sides={Path(r['native']['source']).parent.name for r in rows}
    side,=sides
    stance={'left-stance':'left','right-stance':'right'}[side]
    if not args.in_place:
        subprocess.run(['rsync','-a',str(HERE/'dart_wrist_surface.py'),f'llm-60:{CHECKOUT}/{BASE}/'],check=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        from functools import partial
        reviews = list(pool.map(partial(review,in_place=args.in_place),[(r,budgets[r['native']['trial']]) for r in rows]))
    report = dict(cameras=CAMERAS,takes=reviews)
    (folder/'review.json').write_text(json.dumps(report,indent=2)+'\n')
    template = (HERE/'dip_review_template.html').read_text()
    payload = json.dumps(report).replace('<',r'\u003c')
    (folder/'index.html').write_text(template.replace('__REPORT__',payload).replace('__STANCE__',stance))


if __name__ == '__main__':
    main()
