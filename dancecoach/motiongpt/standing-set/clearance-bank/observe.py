"""Freeze the phone-class full-frame observer in an RGB-only sandbox."""
import hashlib
import json
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile

here=Path(__file__).resolve().parent
observer=here.parents[1]/'ensemble-pilot/observe_poses.py'
model=here.parents[2]/'observer/live-pose/pose_landmarker_lite.task'
rows=json.loads((here/'inventory.json').read_text())
assert len(rows)==len(json.loads((here/'protocol.json').read_text()))
mapping={}
with tempfile.TemporaryDirectory() as tmp:
    base=Path(tmp)
    env=base/'env'
    subprocess.run(['uv','venv','--python','/usr/bin/python3',env],check=True)
    subprocess.run(['uv','pip','install','--offline','--link-mode','copy','--python',env/'bin/python','mediapipe==0.10.32'],check=True)
    imgs=base/'frames'
    imgs.mkdir()
    for row in rows:
        if row['duplicate_of']:
            continue
        clip=f"clearance-{row['seed']}"
        captures=json.loads((here/clip/'capture/capture.json').read_text())
        for shot in captures:
            v,t=shot['view'],shot['tick']
            source=here/clip/'capture'/v/f'{t:04d}.png'
            h=hashlib.sha256(source.read_bytes()).hexdigest()
            assert h==shot['sha256']
            name=hashlib.sha256(str(source.relative_to(here)).encode()).hexdigest()+'.png'
            shutil.copyfile(source,imgs/name)
            mapping[name]=dict(clip=clip,tick=t,view=v)
    args=['bwrap','--unshare-all','--clearenv','--die-with-parent','--ro-bind','/usr','/usr',
          '--symlink','usr/lib','/lib','--symlink','usr/lib64','/lib64','--ro-bind',env,'/env',
          '--ro-bind',imgs,'/frames','--ro-bind',model,'/model.task','--ro-bind',observer,'/observe.py',
          '--tmpfs','/tmp','--proc','/proc','--dev','/dev','--setenv','HOME','/tmp','--setenv','OMP_NUM_THREADS','1',
          '/env/bin/python','/observe.py']
    cropped='--crops' in sys.argv
    if cropped:
        args.append('--crops')
    result=json.loads(subprocess.check_output(args))
    assert set(result['rows'])==set(mapping)
    (here/('crop-predictions.json' if cropped else 'predictions.json')).write_text(json.dumps(result))
    (here/'images.json').write_text(json.dumps(mapping))
