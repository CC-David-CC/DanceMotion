"""Package the public synthetic images and pair scores for the laboratory viewer."""
import json
from pathlib import Path
import shutil
import numpy as np

root=Path(__file__).resolve().parents[1]
src=root/'dataset/wrist-patch-refiner/held-out-wave-482'
dst=root/'site/6/wrist-camera-pairs'
(dst/'images').mkdir(exist_ok=True)
frames=[dict(views={},pairs={}) for _ in range(12)]
for row in json.loads((src/'observations.json').read_text()):
    layout,view,tick=(row[k] for k in ('layout','view','tick'))
    target=np.load(src/layout/'capture'/(view+'-targets.npy'))[tick,0,21]*.75-.125
    filename=f'{layout}-{view}-{tick:03}.jpg'
    shutil.copyfile(src/'inference/rgb'/filename,dst/'images'/filename)
    frames[tick]['views'][layout+'/'+view]=dict(image='images/'+filename,truth=target.tolist(),raw=row['raw'],refined=row['refined'])
for r in json.loads((src/'multiview-scores.json').read_text())['rows']:
    if r['policy']!='all-listed' or len(r['views'])!=2:continue
    f=frames[r['tick']]
    f['time']=r['time_s']
    group='|'.join(r['views'])
    f['pairs'].setdefault(group,{})[r['method']]=dict(accepted=r['accepted'],error=r['error_cm'])
assert all(len(f['pairs'])==6 and len(f['views'])==4 for f in frames)
(dst/'frames.json').write_text(json.dumps(frames,separators=(',',':'))+'\n')

# Index the same moment for the two observers in the lab coach's evidence catalog.
catalog_path=dst.parent/'events.json'
catalog=json.loads(catalog_path.read_text())
pair='low-high/front|low-high/orbit'
sample=next(i for i,f in enumerate(frames,1) if f['pairs'][pair]['raw']['accepted'] and f['pairs'][pair]['raw']['error']>5)
for method,title in [('raw','ViTPose'),('refined','patch refiner')]:
    result=frames[sample-1]['pairs'][pair][method]
    accepted=[f['pairs'][pair][method] for f in frames if f['pairs'][pair][method]['accepted']]
    event_id='wave482-low-high-'+method
    catalog['events']=[e for e in catalog['events'] if e['id']!=event_id]
    catalog['events'].append(dict(id=event_id,session='Wave 482 · low and high camera wrist tracking',
        subject='dancer_001 right wrist',video='wrist-camera-pairs/',sample=sample,model=method,camera_pair=pair,
        start_s=frames[sample-1]['time'],end_s=frames[sample-1]['time'],
        label=f'Wave 482 low and high cameras · {title} at sample {sample}',
        method=title,reported=result['accepted'],reported_error_cm=round(result['error'],2) if result['accepted'] else None,
        samples=len(frames),reported_total=len(accepted),within_5cm_total=sum(r['error']<=5 for r in accepted),
        coverage='Twelve synchronized samples evaluated against the simulated wrist. Stereo reporting requires agreement within 3 pixels of each camera mark.'))
catalog_path.write_text(json.dumps(catalog,indent=2)+'\n')
