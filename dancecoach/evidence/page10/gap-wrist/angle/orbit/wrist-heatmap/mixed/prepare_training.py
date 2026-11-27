"""Replace three wave sources with three basic phrases. Match each camera and source quota."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
here=Path(__file__).resolve().parent
base=here.parent
sys.path.insert(0,str(base))
from prepare import angle,gray,parts,project,source_id,trial
root=angle.parents[3]
suite=root/'motiongpt/standing-set'
motions={'raise-left':suite/'candidates/raise-left-261125461/standing-controller-50hz-d450-world-arms2x',
         'raise-right':suite/'raise-right/standing-controller-50hz-d450-world-arms2x',
         'open-arms':suite/'open-arms/standing-controller-50hz-d450'}
test=[trial(420),trial(451),suite/'candidates/raise-right-261125471/standing-controller-50hz-d450-world-arms2x',
      suite/'candidates/raise-left-261125470/standing-controller-50hz-d450-world-arms2x']
test_ids={source_id(t.parent) for t in test}
old=json.loads((base/'training.json').read_text())
new_ids={source_id(t.parent) for t in motions.values()}|{old['sources'][0]['motion']}
assert len(new_ids)==4 and len(test_ids)==4 and not new_ids & test_ids
with np.load(base/'training.npz') as bank:
    n=sum(s['count'] for s in old['sources'] if s['seed']==481)
    images=list(bank['x'][:n]);labels=list(bank['xy'][:n])
log=list(old['sources'][:3])
for (name,path),old_seed in zip(motions.items(),(482,483,453)):
    with np.load(path/'motion.npz') as m:
        world=m['positions_y_up'][:,parts][:,:,[0,2,1]]*[1,-1,1]
    for az in (0,90):
        cameras=angle/('481-angle0' if az==0 else '481')/'cameras.json'
        out=here/'renders'/name/str(az)
        out.mkdir(parents=True,exist_ok=True)
        subprocess.run([sys.executable,str(root/'motiongpt/render_bend_skin.py'),'--trial',str(path),'--output',str(out/'capture.mp4'),
                        '--frames-dir',str(out/'rgb'),'--stride','2','--plain','--calibration',str(cameras)],check=True)
        for view,c in json.loads(cameras.read_text())['views'].items():
            if az==90 and view=='front':continue
            quota=next(s['count'] for s in old['sources'] if s['seed']==old_seed and s['angle']==az and s['view']==view)
            files=sorted((out/'rgb'/view).glob('*.png'))
            idx=np.linspace(0,len(files)-1,quota).round().astype(int)
            assert len(set(idx))==quota
            ticks=2*idx
            images.extend(gray(files[k]) for k in idx)
            labels.extend(project(world[ticks],c))
            log.append(dict(phrase=name,trial=str(path.relative_to(root)),count=quota,view=view,angle=az,ticks=ticks.tolist(),motion=source_id(path.parent)))
assert len(images)==702
np.savez_compressed(here/'training.npz',x=np.stack(images),xy=np.stack(labels).astype('float32'))
(here/'training.json').write_text(json.dumps(dict(sources=log,eval_ids=sorted(test_ids),training_sha256=hashlib.sha256((here/'training.npz').read_bytes()).hexdigest()),indent=2)+'\n')
