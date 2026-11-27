"""Compare the two RGB training sets and upstream baseline on exactly the same wrists."""
import json
from pathlib import Path
import numpy as np
site=Path(__file__).resolve().parents[3]/'site/6/ensemble-views/transfer'
output={}
for name,dir_ in [('changed',site),('earlier',site/'original')]:
    errors={}
    for model,prefix in [('upstream',''),('kinematic','rgb-heatmap-'),('actuated','physical-rgb-heatmap-')]:
        rows=json.loads((dir_/f'shared-{prefix}rgb-grid-wrist-fusion.json').read_text())
        errors[model]={(r['scene'],r['tick'],r['track'],r['joint']):r for r in rows if r['error_m'] is not None}
    keys=sorted(set.intersection(*(set(e) for e in errors.values())))
    summary={}
    for model,rows in errors.items():
        sample=np.array([rows[k]['error_m'] for k in keys])
        relative=[rows[k]['error_m']/rows[k]['arm_length_m'] for k in keys]
        summary[model]=dict(median_cm=float(100*np.median(sample)),p90_cm=float(100*np.percentile(sample,90)),
                            median_arm_lengths=float(np.median(relative)))
    output[name]=dict(shared_wrist_times=len(keys),reference_wrist_times=96,results=summary,
                      lower_than_upstream=sum(errors['actuated'][k]['error_m']<errors['upstream'][k]['error_m'] for k in keys))
(site/'paired-wrist-errors.json').write_text(json.dumps(output,indent=2)+'\n')
print(json.dumps(output,indent=2))
