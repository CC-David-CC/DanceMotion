from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import json
here=Path(__file__).resolve().parent
base=here.parents[1];root=base.parents[5]
previous=here.parent/'agreement/bundle'
folder=here/'sample'
folder.mkdir(exist_ok=True)
seq='left911small';shirt='blue'
source=base.parent/seq
rows=json.loads((here/'agreement'/f'decisions-{seq}-{shirt}.json').read_text())['rows']
row=next(r for r in rows[50:] if 'raw' in r['accepted'])
tick=row['tick']
for v in ('front','oblique'):
    (folder/f'{v}.png').write_bytes((source/shirt/'rgb'/v/f'frame-{tick+1:04d}.png').read_bytes())
views=json.loads((source/'cameras.json').read_text())['views']
views['oblique']['world_to_camera']=views['oblique']['world_to_camera'][tick]
(folder/'sample-cameras.json').write_text(json.dumps(dict(views=views),indent=2)+'\n')
(folder/'expected.json').write_text(json.dumps(dict(source_capture=seq,tick=tick,side='left',status='accepted',wrist_world_m=row['world_m']),indent=2)+'\n')
runner=(previous/'infer_pair.py').read_text().replace("('waves.pt','mixed.pt')","('mixed.pt','mirrored.pt')")
with ZipFile(root/'site/10/camera-gap/mirrored-arm-models.zip','w',ZIP_DEFLATED) as z:
    z.writestr('infer_pair.py',runner)
    for f in ('model.py','pair_views.py'):z.write(previous/f,f)
    for f in folder.iterdir():z.write(f,f.name)
    z.write(here.parent/'arm-heatmaps.pt','mixed.pt');z.write(here/'arm-heatmaps.pt','mirrored.pt')
    z.write(base/'run.py','run.py');z.write(here/'run.json','mirrored-training.json')
    z.write(here.parent/'training.npz','training.npz');z.write(here.parent/'training.json','sources.json')
    z.write(here/'agreement/results.json','scores.json');z.write(here/'protocol.json','protocol.json')
    z.writestr('README.txt','Run python infer_pair.py front.png oblique.png sample-cameras.json --side left using PyTorch, SciPy, NumPy and opencv-python-headless. Compare wrist_world_m with expected.json (tolerance 1 mm). Two synchronized 320 px panels of one synthetic dancer and known Blender calibration in meters are required. Models estimate all six shoulder/elbow/wrist points; both views must agree within 4 pixels between the models before triangulation. Separate real-room qualification is outstanding. Training used run.py --mirror-training on llm-60; the control used run.py with identical data. Each training run writes arm-heatmaps.pt.\n')
