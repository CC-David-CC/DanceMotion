"""Test retrospective two-repetition comparisons for sensitivity to filtering."""
import json
from pathlib import Path

here = Path(__file__).resolve().parent
site = here.parents[2]/'site/6'


from wave_timing_rules import decision

def key(row):
    return '/'.join(row[k] for k in ('scene','models','threshold'))

source = json.loads((site/'wave-filter-comparison.json').read_text())['rows']
# Only supply camera crossing times and pair membership to the decision function.
decisions = {}
for row in source:
    inputs = [{k:row[name][k] for k in ('paired_crossings_s','crossings_s')} for name in ('raw','median')]
    decisions[key(row)] = decision(*inputs)
consensus = {}
for row in source:
    if row['models']!='original':
        continue
    scene,threshold = row['scene'],row['threshold']
    original = decisions[f'{scene}/original/{threshold}']
    varied = decisions[f'{scene}/varied/{threshold}']
    agreement = original['status']==varied['status']=='compare' and original['longer']==varied['longer']
    consensus[f'{scene}/{threshold}'] = dict(status='compare' if agreement else 'withhold',
                                            longer=original['longer'] if agreement else None)
(here/'arm-heatmap-transfer/model-consensus-decisions.json').write_text(json.dumps(consensus,indent=2)+'\n')
freeze = here/'arm-heatmap-transfer/filter-timing-decisions.json'
freeze.write_text(json.dumps(decisions,indent=2)+'\n')
scored = json.loads(freeze.read_text())
for row in source:
    result = scored[key(row)]
    t = row['reference_crossings_s']
    assert len(t)==4
    delta_ms = round(1000*((t[3]-t[2])-(t[1]-t[0])))
    result.update(reference_duration_difference_ms=delta_ms,raw_timing_pass=row['raw']['count_and_timing_pass'])
    if result['status']=='compare':
        result['ordering_correct'] = delta_ms!=0 and result['longer']==(2 if delta_ms>0 else 1)
summary = dict(total=len(scored),compared=sum(r['status']=='compare' for r in scored.values()),
               correct_order=sum(r.get('ordering_correct',False) for r in scored.values()),
               accepted_with_reference_timing=sum(r['status']=='compare' and r['raw_timing_pass'] for r in scored.values()),
               withheld_despite_reference_timing=sum(r['status']=='withhold' and r['raw_timing_pass'] for r in scored.values()))
for row in source:
    if row['models']=='original':
        group = consensus[f"{row['scene']}/{row['threshold']}"]
        if group['status']=='compare':
            group['ordering_correct'] = scored[key(row)]['ordering_correct']
summary['model_consensus'] = dict(total=len(consensus),compared=sum(r['status']=='compare' for r in consensus.values()),
                                  correct_order=sum(r.get('ordering_correct',False) for r in consensus.values()))
report = dict(summary=summary,rule='Require two complete pairs in both tracks, no extra crossing, at most 40 ms change per crossing, and the same strictly longer interval between crossings.',
              scope='Development screen on 24 related configurations of two synthetic performances.',conditions=scored,cross_model_ordering=consensus)
(site/'wave-timing-decisions.json').write_text(json.dumps(report,indent=2)+'\n')
print(summary)
for k,r in scored.items():
    if r['status']=='compare': print(k,r)

# This decision has its own recording context so a visitor can distinguish either model's
# estimate from the conclusion available when both are consulted.
session = 'Gray planted wave — disagreement about which repetition took longer'
catalog=site/'events.json'
data=json.loads(catalog.read_text())
events=[]
for number in (1,2):
    original=scored['mesh-gray/original/fixed']
    varied=scored['mesh-gray/varied/fixed']
    example=next(r for r in source if r['scene']=='mesh-gray' and r['threshold']=='fixed' and r['models']=='varied')
    pair=example['raw']['paired_crossings_s'][number-1]
    events.append(dict(session=session,id=f'gray-wave-order-disagreement-{number}',subject='longer-torso simulated dancer, right wrist',
                       label=f'Wave {number} timing disagreement across frozen observers',video='planted-wave-flow.mp4',
                       start_s=pair[0],end_s=pair[1],repetition=number,
                       original_model_interval_ms=original['raw_between_crossings_ms'][number-1],
                       varied_model_interval_ms=varied['raw_between_crossings_ms'][number-1],
                       camera_only_conclusion='Withhold which wave took longer. Original models favor wave one and varied-background models favor wave two.',
                       evaluator_conclusion='The simulator measured a longer second wave by 140 ms between crossings.',
                       producer='Two frozen stereo pose-model pairs, optical flow and paired 8 cm right-wrist crossings.',
                       uncertainty='These intervals use the varied model crossing times for playback. Agreement with its own smoothed track did not resolve the disagreement between models.'))
data['events']=[e for e in data['events'] if e['session']!=session]+events
catalog.write_text(json.dumps(data,indent=2)+'\n')
