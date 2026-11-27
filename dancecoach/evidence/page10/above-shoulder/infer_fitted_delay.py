"""Run the original estimator on sole-fitted renders with the same person boxes and correction weights."""
from pathlib import Path
import json
import subprocess
import tempfile
import numpy as np
from fit_view_height import here,standing,features,predict,read,digest

bank=standing/'proportion-transfer-bank'
original=bank/'camera-test-rotated'
job=here/'sole-fitted'
remote='dancecoach-vision/delay-sole-fitted'
manifest=read(original/'vitpose-inputs.json')
with tempfile.TemporaryDirectory() as tmp:
    staging=Path(tmp)
    rgb=staging/'rgb'
    rgb.mkdir()
    for m in manifest:
        view,index=m['case'].split('-')
        source=job/'capture' if view=='front' else bank/'corrected-feet/capture'
        img=source/view/index
        (rgb/m['case']).symlink_to(img.resolve())
        m['sha256']=digest(img)
    (job/'boxes.json').write_text(json.dumps(manifest,separators=(',',':'))+'\n')
    subprocess.run(['ssh','llm-60',f'mkdir -p {remote}/rgb'],check=True)
    subprocess.run(['rsync','-rtL',str(rgb)+'/',f'llm-60:{remote}/rgb/'],check=True)
    script=standing.parents[1]/'motiongpt/ensemble-pilot/carry-evidence/proportions/stereo/vitpose/infer.py'
    subprocess.run(['rsync','-rt',str(job/'boxes.json'),str(script),f'llm-60:{remote}/'],check=True)
subprocess.run(['ssh','llm-60',f'cd {remote} && HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONPATH=$HOME/dancecoach-vision/deps ~/DanceMotion-Kimodo-Pilot/.venv/bin/python infer.py ../point-tracking/detector/torso/box/vitpose/model'],check=True)
subprocess.run(['rsync','-rt',f'llm-60:{remote}/predictions.json',str(job/'vitpose-native.json')],check=True)
native=read(job/'vitpose-native.json')
assert native['manifest_sha256']==digest(job/'boxes.json')
assert native['model_hashes']==read(original/'vitpose-native.json')['model_hashes']
arms={r['case']:features(r['poses'],0) for r in native['rows']}
dest=here.parents[2]/'site/6/wrist-hold/equal/delay'
series=read(dest/'frames.json')
assert len(arms)==2*len(series)
settings=read(here/'corrected-duration-results.json')['training']
models={}
for name in ('single','paired'):
    path=here/(name+'-view-height.npz')
    assert digest(path)==settings[name]['weights_sha256']
    models[name]=np.load(path)
out=[]
for f in series:
    i=f['tick']
    a,b=[arms[f'{v}-{i:04}.png'] for v in ('front','orbit')]
    single=predict(models['single'],a)
    both=a is not None and b is not None and not f['dropped']
    out.append(dict(tick=i,single=single,paired=predict(models['paired'],a+b) if both else single,pair_measurable=both))
(dest/'fitted-wrists.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
print(out[26:28])
