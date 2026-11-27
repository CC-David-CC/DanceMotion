"""Truth-assisted diagnostic only: supply all dancers' projected skeleton extents."""
import json
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
root=here.parents[5]
rows=json.loads((here.parent/'boxes.json').read_text())
for case,scene in [('travel','travel-scenes/travel-two'),('orbit','crossing-scenes/orbit-two')]:
    for view in ('front','orbit'):
        with np.load(root/scene/'blender-shared'/(view+'.npz')) as f:
            xy=f['uv_px']
        for r in rows:
            if (r['case'],r['view'])!=(case,view):continue
            lo,hi=xy[r['tick']].min(axis=1),xy[r['tick']].max(axis=1)
            wh=hi-lo
            lo=np.maximum(0,lo-.1*wh)
            hi=np.minimum([640,480],hi+.1*wh)
            r['boxes']=np.concatenate([lo,hi-lo],axis=1).tolist()
(here/'boxes.json').write_text(json.dumps(rows,separators=(',',':'))+'\n')
