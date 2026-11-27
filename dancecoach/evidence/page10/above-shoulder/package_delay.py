"""Package one rotated camera sequence with original prediction and revised capture-time estimate."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
from fit_view_height import here,standing,rows

folder=standing/'proportion-transfer-bank/camera-test-rotated'
clip='left-raise'
capture=folder/clip/'capture'
dest=here.parents[2]/'site/6/wrist-hold/equal/delay'
dest.mkdir(parents=True,exist_ok=True)
features=dict(rows(folder))
record=next(r for r in json.loads((here/'lag-view-predictions.json').read_text()) if
            (r['layout'],r['clip'],r['view'],r['side'],r['lag'])==(folder.name,clip,'front',0,4))
ts=np.asarray(record['times'])
np.testing.assert_allclose(np.diff(ts),.1)
truth=np.load(capture/'front-targets.npy')[:,0][:,[16,18,20]]
height=(truth[:,0,1]-truth[:,2,1])/np.linalg.norm(np.diff(truth,axis=1),axis=2).sum(1)
frames=[]
for i,t in enumerate(ts):
    single,_,_,paired=record['predicted'][i]
    dropped=i in record['dropped_ticks']
    for view in ('front','orbit'):
        if dropped and view=='orbit':continue
        with Image.open(capture/view/f'{i:04}.png') as img:
            img.thumbnail((384,288))
            img.save(dest/f'{view}-{i}.webp',quality=84)
    frames.append(dict(tick=i,capture_s=round(t,2),single=single,paired=paired,
                       dropped=dropped,pair_measurable=not dropped and features[clip,'front',i,0]['paired'] is not None,
                       reference=float(height[i])))
(dest/'frames.json').write_text(json.dumps(frames,separators=(',',':'))+'\n')
