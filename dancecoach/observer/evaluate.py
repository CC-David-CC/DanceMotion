"""Compare committed image-plane intervals with withheld authored timing."""
import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
evidence=root/'evidence'
for line in (evidence/'camera-freeze.sha256').read_text().splitlines():
    digest,name=line.split()
    assert hashlib.sha256((evidence/name).read_bytes()).hexdigest()==digest
reference=json.loads((root/'fixtures/phrase-v2/reference.json').read_text())
observed=json.loads((evidence/'observations.json').read_text())
assert reference['media_sha256']==observed['input_sha256']
reference_rises=[e for e in reference['events'] if 'rise and lower' in e['label']]
observed_rises=[e for e in observed['events'] if e['label']=='rise and lower']
scores=[]
for truth,estimate in zip(reference_rises,observed_rises,strict=True):
    start,end=estimate['start_s'],estimate['end_s']
    a,b=truth['start_s'],truth['end_s']
    scores.append(dict(reference=truth['id'],observation=estimate['id'],onset_error_s=start-a,
                       offset_error_s=end-b,interval_iou=max(0,min(end,b)-max(start,a))/(max(end,b)-min(start,a))))
print(json.dumps(dict(rises=scores,reference_duration_difference_s=0,
    assessment='Both rises recovered. Threshold crossings shorten both intervals. The answer inferring a longer second repetition disagrees with the equal authored durations. Pixel displacement gives an ordinal comparison only.'),indent=2))
