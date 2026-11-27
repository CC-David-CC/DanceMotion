"""Give the observer only anonymized RGB files, installed runtime and frozen model."""
import hashlib
import json
import subprocess
import shutil
import tempfile
from pathlib import Path
root=Path(__file__).resolve().parent
import sys
crops='--crops' in sys.argv
grid=next((flag for flag in ('--gray-grid','--rgb-grid') if flag in sys.argv),None)
if crops and grid:raise ValueError('Select one crop method')
prefix=grid[2:]+'-' if grid else ('cropped-' if crops else '')
travel='--travel' in sys.argv
crossing=travel or '--crossing' in sys.argv
original_rig='--original-rig' in sys.argv
transfer=original_rig or '--transfer' in sys.argv
scene_root=root/('travel-scenes' if travel else 'crossing-scenes' if crossing else 'transfer-scenes' if transfer else 'scenes')
isolated='--isolated' in sys.argv
shared=crossing or transfer or isolated or '--shared-color' in sys.argv
double=shared or '--double' in sys.argv
render_dir='blender-isolated' if isolated else 'blender-original' if original_rig else 'blender-shared' if shared else 'blender-640' if double else 'blender'
out=root/('travel-observer' if travel else 'crossing-observer' if crossing else 'original-observer' if original_rig else 'transfer-observer' if transfer else 'pose-evaluation-isolated' if isolated else 'pose-evaluation-shared' if shared else 'pose-evaluation-640' if double else 'pose-evaluation')
out.mkdir(exist_ok=True)
mapping={}
with tempfile.TemporaryDirectory() as tmp:
    job=Path(tmp)
    env=job/'env'
    subprocess.run(['uv','venv','--python','/usr/bin/python3',str(env)],check=True)
    subprocess.run(['uv','pip','install','--offline','--link-mode','copy','--python',str(env/'bin/python'),'mediapipe==0.10.32'],check=True)
    frames=job/'frames';frames.mkdir()
    for path in sorted(scene_root.glob(f'*/{render_dir}/*/*.png')):
        relative=str(path.relative_to(root))
        key=hashlib.sha256(relative.encode()).hexdigest()+'.png'
        shutil.copyfile(path,frames/key)
        mapping[key]=relative
    assert len(mapping)==(202 if crossing else 40 if transfer else 80 if double else 240)
    model=root.parents[1]/'observer/live-pose/pose_landmarker_lite.task'
    command=['bwrap','--unshare-all','--clearenv','--die-with-parent','--ro-bind','/usr','/usr','--symlink','usr/lib','/lib',
             '--symlink','usr/lib64','/lib64','--ro-bind',str(env),'/env','--ro-bind',str(frames),'/frames',
             '--ro-bind',str(model),'/model.task','--ro-bind',str(root/'observe_poses.py'),'/observe.py','--tmpfs','/tmp',
             '--proc','/proc','--dev','/dev','--setenv','HOME','/tmp','--setenv','OMP_NUM_THREADS','1','/env/bin/python','/observe.py']
    command+=([grid] if grid else ['--crops'] if crops else [])
    if crossing:
        from concurrent.futures import ThreadPoolExecutor
        shards=[job/f'part-{i}' for i in range(4)]
        for shard in shards:shard.mkdir()
        for i,file in enumerate(sorted(frames.iterdir())):file.rename(shards[i%len(shards)]/file.name)
        def run_part(shard):
            cmd=command.copy()
            cmd[cmd.index(str(frames))]=str(shard)
            return json.loads(subprocess.check_output(cmd))
        with ThreadPoolExecutor(max_workers=4) as pool:parts=list(pool.map(run_part,shards))
        records={k:v for part in parts for k,v in part['rows'].items()}
        predictions=json.dumps({**parts[0],'rows':records},allow_nan=False).encode()
    else:
        predictions=subprocess.check_output(command)
    assert json.loads(predictions)['rows'].keys()==mapping.keys()
    (out/(prefix+'frozen.json')).write_bytes(predictions)
(out/'images.json').write_text(json.dumps(mapping,indent=2)+'\n')
