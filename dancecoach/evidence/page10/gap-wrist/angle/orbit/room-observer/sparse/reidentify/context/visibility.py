"""Join the separate cuff appearance control only after freezing unmarked RGB tracks."""
from pathlib import Path
import json
import numpy as np
from PIL import Image

here=Path(__file__).resolve().parent
take='wave914small'
cuff=here.parents[2]/'handedness/cuff/observations'/take/'room'
scores=json.loads((here/'scores.json').read_text())
losses=json.loads((here.parent/'cotracker-scores.json').read_text())[take]['interruptions']
rows=[]
for row in scores[take+'/arm']['rows'][1:]:
    counts=[]
    for view in ('front','oblique'):
        pix=np.asarray(Image.open(cuff/view/f"frame-{row['tick']+1:04d}.jpg"),dtype=int)
        r,g,b=pix.transpose(2,0,1)
        counts.append(int(((r>110)&(b>100)&(r-g>65)&(b-g>55)).sum()))
    rows.append(dict(tick=row['tick'],interruption=row['tick'] in losses,cuff_pixels=counts,
                     model_visible=row['visible'],reported=row['error_cm'] is not None))
selected=[r for r in rows if r['interruption']]
report=dict(cuff_visible_both_at_loss=sum(min(r['cuff_pixels'])>=4 for r in selected),
            model_visible_both_at_loss=sum(all(r['model_visible']) for r in selected),tested=len(selected),rows=rows)
(here/'visibility.json').write_text(json.dumps(report,indent=2)+'\n')
print({k:v for k,v in report.items() if k!='rows'})
