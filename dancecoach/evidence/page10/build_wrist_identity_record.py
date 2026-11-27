"""Group verified wrong-side calls by playable frame for the public coach."""
import json
from pathlib import Path
root = Path(__file__).resolve().parents[2]
scores = json.loads((root/'evidence/page10/phone-camera-rotation/bilateral-separation/scores.json').read_text())['open']
events = {}
for row in scores['wrong_rows']:
    tick = row['tick']
    event = events.setdefault(tick,dict(id=f'w{tick}',start_s=tick/5,wrong_sides=[],
        front_margin_px=round(row['views'][0]['gap_px'],2),orbit_margin_px=round(row['views'][1]['gap_px'],2)))
    event['wrong_sides'].append('right' if row['side'] else 'left')
    event['camera_height_direction']='above' if row['estimated_m']>0 else 'below'
record = dict(session="One simulated open-arms performance sampled at 5 Hz in two calibrated views.",
    source="Retrospective review of model wrist estimates against known simulated left and right wrists.",
    rule="For a named wrist claim both views must have more than two pixels between wrist regions derived from direct and reflected estimates.",
    interpretation="Each wrong-side estimate was closer to the opposite simulated wrist. This does not establish that the dancer performed incorrectly.",
    reports=scores['total'],wrong_calls=scores['wrong_before'],retained=scores['retained'],
    wrong_calls_retained=scores['wrong_retained'],events=list(events.values()))
(root/'site/10/wrist-track/identity-record.json').write_text(json.dumps(record,indent=2)+'\n')
