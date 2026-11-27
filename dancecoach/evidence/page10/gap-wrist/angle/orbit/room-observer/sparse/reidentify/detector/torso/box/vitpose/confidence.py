"""Post-score inspection of the selected wrist heatmap in both views."""
import json
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
saved=np.load(here/'heatmaps.npz')
scores=json.loads((here/'scores.json').read_text())['scores']
rows=[]
for row in json.loads((here/'frozen.json').read_text()):
    if row['method']!='arm_torso' or row['world_m'] is None:continue
    chosen=next(c for c in row['candidates'] if c['world_m']==row['world_m'])
    app=row['appearance'];tick=row['tick']
    peaks=[]
    for view,side in zip(('front','oblique'),chosen['sides']):
        name=f"open713large/{app}/{view}/frame-{tick+1:04d}.jpg"
        peaks.append(float(saved[name][9+side].max()))
    error=scores[f'open713large/{app}/arm_torso']['all']['errors_cm'][str(tick)][1]
    rows.append(dict(appearance=app,tick=tick,peaks=peaks,min_peak=min(peaks),error_cm=error))
summary={}
for label,subset in [('within_10cm',[r for r in rows if r['error_cm']<=10]),('over_10cm',[r for r in rows if r['error_cm']>10])]:
    values=[r['min_peak'] for r in subset]
    summary[label]=dict(n=len(subset),minimum=min(values),maximum=max(values),median=float(np.median(values)))
print(summary)
(here/'peak-audit.json').write_text(json.dumps(dict(summary=summary,rows=rows),indent=1)+'\n')
