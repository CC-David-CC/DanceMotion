"""Score persisted observer decisions with withheld reference dancer and joint records."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root))
from reference_assignment import reference_assignment

site=root.parents[1]/'site/6/ensemble-views/transfer'
protocol=json.loads((here/'protocol.json').read_text())
summary={}
for rig,dirname in [('changed','blender-shared'),('earlier','blender-original')]:
    capture=root/'transfer-scenes/physical-six'/dirname
    info=json.loads((capture/'report.json').read_text())
    names=info['joints']
    decision_file=here/(rig+'-decisions.json')
    decisions=json.loads(decision_file.read_text())
    inputs=here/(rig+'-inputs.json')
    assert decisions['input_sha256']==hashlib.sha256(inputs.read_bytes()).hexdigest()
    assert decisions['protocol_sha256']==hashlib.sha256((here/'protocol.json').read_bytes()).hexdigest()
    matches={}
    truth={}
    for shot in json.loads(inputs.read_text()):
        view,tick=shot['view'],shot['tick']
        with np.load(capture/(view+'.npz')) as data:
            i,=np.flatnonzero(data['ticks']==tick)
            matches[tick,view],_=reference_assignment(shot['poses'],data['uv_px'][i],names)
            truth[tick]=data['joint_positions_world'][i]
    scored=[]
    for row in decisions['rows']:
        tick=row['tick']
        ids=[matches[tick,v].get(d) for v,d in zip(row['views'],row['detection_ids'])]
        label='unresolved' if None in ids else 'different_dancers' if ids[0]!=ids[1] else 'same_dancer'
        error=None
        if label=='same_dancer':
            body=truth[tick][ids[0]]
            side=row['wrist'].split('_')[0]
            shoulder,elbow,wrist=[body[names.index(side+'_'+part)] for part in ('shoulder','elbow','wrist')]
            length=np.linalg.norm(wrist-elbow)+np.linalg.norm(elbow-shoulder)
            error=float(np.linalg.norm(wrist-row['world_m'])/length)
        scored.append(dict(**row,reference_tracks=ids,association=label,error_arm_lengths=error,
                           accurate=error is not None and error<=protocol['max_error_arm_lengths']))
    opportunities=len(truth)*10*len(info['tracks'])*2
    assert opportunities==960
    prior=site/('original' if rig=='earlier' else '')/'shared-physical-rgb-heatmap-rgb-grid-pose-scores.json'
    assert len(scored)==json.loads(prior.read_text())['pair_association']['recovered_wrists']
    rules={}
    for rule in protocol['rules']:
        accepted=[r for r in scored if rule['name'] in r['accepted']]
        n=len(accepted)
        good=sum(r['accurate'] for r in accepted)
        missing=sum(r['association']=='unresolved' for r in accepted)
        mismatch=sum(r['association']=='different_dancers' for r in accepted)
        passed=n>0 and good/n>=protocol['benchmark_gate']['min_precision'] and good/opportunities>=protocol['benchmark_gate']['min_fraction_of_all_reference_wrists_correct']
        rules[rule['name']]=dict(accepted=n,correct=good,unresolved=missing,different_dancers=mismatch,
                                 same_dancer_outside_tolerance=n-good-missing-mismatch,passed=passed)
    summary[rig]=dict(opportunities=opportunities,decisions_sha256=hashlib.sha256(decision_file.read_bytes()).hexdigest(),rules=rules)
    (site/(rig+'-wrist-decisions.json')).write_text(json.dumps(scored,indent=2)+'\n')
(site/'wrist-confidence.json').write_text(json.dumps(dict(protocol=protocol,rigs=summary),indent=2)+'\n')
print(json.dumps(summary,indent=2))
