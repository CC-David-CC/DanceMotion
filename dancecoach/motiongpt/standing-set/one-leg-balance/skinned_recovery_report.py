"""Summarize availability, raised-side decisions and side swaps on the verified hold intervals."""
import json
from pathlib import Path
from collections import Counter
from score import here,digest

runs=json.loads((here/'recovery-audit.json').read_text())
summary=[]
for prefix,scale in [('',1),('skinned-',1),('trained-',1),('scale-0.85-trained-',0.85),('scale-1.15-trained-',1.15),
                     ('tracked-',1),('scale-0.85-tracked-',0.85),('scale-1.15-tracked-',1.15)]:
    path=here/(prefix+'recovery-rgb-evaluation.json')
    for trial in json.loads(path.read_text())['trials']:
        side=trial['stance']
        root=here/f'balance-{side}-{scale}-views'
        reference,=[r for r in runs if r['scale']==scale and r['stance']==side]
        begin,end=reference['hold']['interval_s']
        counts=Counter()
        for row in trial['records']:
            if not begin<=row['frame']/50<=end:
                continue
            counts['hold_samples']+=1
            d=row['estimate_m']
            if d is None:
                counts['unavailable']+=1
            else:
                counts['accepted']+=1
                signed=d if side=='left' else -d
                counts['correct_raised_side' if signed>.03 else 'opposite_raised_side' if signed<-.03 else 'within_threshold']+=1
        summary.append(dict(appearance='skinned' if prefix else 'stick',observer='resized templates and optical flow' if prefix.endswith('tracked-') else 'trained templates' if prefix.endswith('trained-') else 'MediaPipe Lite',stance=side,scale=scale,
                            model_input='Two RGB streams sampled at 5 Hz; calibration supplied after inference.',
                            motion_sha256=reference['motion_sha256'],camera_sha256=digest(root/'blender-views/calibration-and-joints.json'),
                            scores_sha256=digest(path),accepted=trial['accepted'],total=trial['total'], 
                            both_ankles_per_view=trial['both_ankles_per_view'],correct_categories=trial['correct_height_categories'],
                            mae_m=trial['mae_m'],during_physical_hold=dict(counts)))
(here/'ankle-observer-comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
