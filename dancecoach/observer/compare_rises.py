"""Compare frozen RGB detections against the two authored phrase-start cues."""
import json
from pathlib import Path

site = Path(__file__).resolve().parents[1] / 'site'
reference = json.loads((site/'1/reference.json').read_text())
observer = json.loads((site/'2/observations.json').read_text())
assert reference['media_sha256'] == observer['input_sha256']
fps = observer['fps']
cues = [event for event in reference['events'] if event['id'] in ('e2', 'e3')]
rises = [event for event in observer['events'] if event['label'] == 'rise and lower']
assert len(rises) == len(cues) == 2
events = []
for number, (cue, rise) in enumerate(zip(cues, rises), 1):
    assert cue['start_s'] <= rise['start_s'] < rise['end_s'] <= cue['end_s']
    events.append({**rise, 'label': f'Rise {number}', 'cue_s': cue['start_s'],
                   'frames_from_cue_to_detection': round((rise['start_s'] - cue['start_s']) * fps)})
record = dict(session=reference['session'], view=reference['view'], input_sha256=observer['input_sha256'],
              fps=fps, cue_source='Authored start of each repetition in phrase-v2, used after RGB detection.',
              onset_method='First of at least three frames with silhouette top at least two pixels above its starting level.',
              limits='One-frame sampling resolution. Threshold crossing measures visible displacement. Physical onset, beat accuracy, and heel height cannot be inferred from these measurements.',
              second_minus_first_delay_frames=events[1]['frames_from_cue_to_detection']-events[0]['frames_from_cue_to_detection'],
              second_minus_first_peak_px=events[1]['peak_top_edge_rise_px']-events[0]['peak_top_edge_rise_px'],
              events=events)
(site/'5/comparison.json').write_text(json.dumps(record, indent=2)+'\n')
