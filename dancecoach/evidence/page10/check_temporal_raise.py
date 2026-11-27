"""Test causal confirmation of an above-shoulder observation on frozen phone-camera pairs."""
from pathlib import Path
from collections import Counter
import json

root = Path(__file__).resolve().parent/'phone-camera-rotation'
layouts = {'prior_raises':root/'vitpose', 'body_transfer':root/'body-transfer/vitpose',
           'open_arms':root/'open-arms-transfer/vitpose', 'open_arms_5hz':root/'open-arms-5hz/vitpose'}
output = root/'temporal-raise'
output.mkdir(exist_ok=True)

def read(path):
    return json.loads(path.read_text())

def key(row):
    return (row['layout'],row['clip'],row['side'],row['tick'])

def supported_raise(row):
    return (row['direct'] is not None and row['direct']['height_m']>0
            and row['learned_height_arm_lengths'] is not None and row['learned_height_arm_lengths']>0)

def freeze(folder):
    previous = {}
    decisions = []
    for r in sorted(read(folder/'stereo-frozen.json'),key=key):
        series = key(r)[:3]
        last = previous.get(series)
        agree = (r['screened'] is not None and r['learned_height_arm_lengths'] is not None
                 and (r['screened']['height_m']>0)==(r['learned_height_arm_lengths']>0))
        positive = supported_raise(r)
        # Input sequences run at 50 physics ticks/s. Accept adjacent samples up to 0.5 s apart.
        consecutive = (last is not None and r['tick']==last['tick']+1
                       and 0<r['source_tick']-last['source_tick']<=25 and supported_raise(last))
        decisions.append(dict(layout=r['layout'],clip=r['clip'],side=r['side'],tick=r['tick'],
                              source_tick=r['source_tick'],baseline=agree,
                              single=positive and not agree, two=bool(positive and consecutive and not agree),
                              preceding_source_tick=last['source_tick'] if consecutive else None))
        previous[series] = r
    return decisions

frozen_path = output/'decisions.json'
frozen_path.write_text(json.dumps({name:freeze(folder) for name,folder in layouts.items()},indent=2)+'\n')
report = {}
for name, decisions in read(frozen_path).items():
    reference = {key(r):r for r in read(layouts[name]/'stereo-scores.json')['rows']}
    counts = Counter()
    for d in decisions:
        r = reference[key(d)]
        assert r['agrees']==d['baseline']
        raised = r['actual_m']>0
        counts['total']+=1
        counts['true_raised']+=raised
        if d['baseline']:
            counts['baseline_reports']+=1
            estimate_raised = r['screened']['height_m']>0
            counts['baseline_false_raised']+=estimate_raised and not raised
            counts['baseline_false_below']+=raised and not estimate_raised
            counts['baseline_wrong_wrist']+=not r['screened']['nearer_correct']
            counts['baseline_correct_raises']+=raised and r['screened']['height_m']>0 and r['screened']['nearer_correct']
        for method in ('single','two'):
            if d[method]:
                counts[method+'_additions']+=1
                counts[method+'_correct_raises']+=raised and r['direct']['nearer_correct']
                counts[method+'_false_raises']+=not raised
                counts[method+'_wrong_wrist']+=not r['direct']['nearer_correct']
                counts[method+'_within_10cm']+=r['direct']['wrist_error_m']<=.10
    report[name]=dict(counts)
(output/'scores.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
