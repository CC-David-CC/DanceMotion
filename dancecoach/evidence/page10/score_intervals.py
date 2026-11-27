"""Compare a scored comparison turn with independent phone reference marks in room time."""
import argparse
import json
import math
from pathlib import Path


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def separation(a, b):
    return abs(a['draw_ms'] - b['draw_ms']) + a['clock_error_ms'] + b['clock_error_ms']


def unique_partner(sample, rows):
    distances = sorted((separation(sample, row), row['frame']) for row in rows
                       if finite(row.get('draw_ms')) and finite(row.get('clock_error_ms'))
                       and row['clock_error_ms'] >= 0)
    if not distances or distances[0][0] > 250:
        return None
    if len(distances) > 1 and distances[0][0] == distances[1][0]:
        return None
    return distances[0][1]


def companion_evidence(timing, question, review):
    def withheld(reason):
        return dict(passed=False, reason=reason)

    if not isinstance(review, dict):
        return withheld('Pair review missing.')
    if (not question.get('turn_id') or review.get('turn_id') != question['turn_id']
            or any(review.get(k) != timing[k] for k in ('room_id', 'protocol'))
            or question['status'] != 'answered' or question['camera'] != 1):
        return withheld('Room, protocol or primary-camera answer does not match.')
    side = timing.get('rehearsal_wrist')
    if side not in ('left', 'right') or review.get('wrist_side') != side:
        return withheld('Reviewed wrist does not match the planned wrist.')
    interval = review.get('interval')
    citations = [e for e in question.get('evidence', []) if e.get('interval') == interval]
    if (interval not in ('original', 'retry') or len(citations) != 1 or
            any(type(review.get(k)) is not int or review[k] != citations[0].get(k)
                for k in ('first_frame', 'last_frame'))):
        return withheld('Reviewed interval does not match a unique citation.')
    samples = review.get('samples')
    streams = timing['observations']
    if not isinstance(samples, list) or len(samples) != 2 or len(streams) != 2:
        return withheld('Two camera samples are required.')
    for camera, (sample, rows) in enumerate(zip(samples, streams), 1):
        if (not isinstance(sample, dict) or type(sample.get('camera')) is not int
                or sample['camera'] != camera or type(sample.get('frame')) is not int
                or not finite(sample.get('draw_ms')) or not finite(sample.get('clock_error_ms'))
                or sample['clock_error_ms'] < 0 or sample.get('wrist_visibility') not in
                ('Visible', 'Hidden', 'Cannot tell')):
            return withheld('Incomplete camera timing or visibility judgment.')
        if len({row['frame'] for row in rows}) != len(rows):
            return withheld('Camera frame numbers are ambiguous.')
        match = next((r for r in rows if r['frame'] == sample['frame']), None)
        if match is None or any(match.get(k) != sample[k] for k in ('draw_ms', 'clock_error_ms')):
            return withheld('Reviewed sample differs from the room timing export.')
    primary, other = samples
    if not review['first_frame'] <= primary['frame'] <= review['last_frame']:
        return withheld('Primary sample is outside the citation.')
    bound = separation(primary, other)
    if (not finite(review.get('separation_upper_ms')) or review['separation_upper_ms'] != bound
            or unique_partner(primary, streams[1]) != other['frame']
            or unique_partner(other, streams[0]) != primary['frame']):
        return withheld('Frames lack a unique mutual timing match within 250 ms.')
    confirmed = review.get('intended_dancer') == 'Same dancer'
    return dict(passed=confirmed, reason='Reviewer marked the same dancer.' if confirmed else
                'Reviewer did not confirm the same dancer.', interval=interval, wrist_side=side,
                separation_upper_ms=bound, samples=samples)


def score(timing, reference, turn, pair_review=None):
    camera = reference['camera']
    if (not timing.get('room_id') or reference['room_id'] != timing['room_id']
            or timing['protocol'] != reference['protocol'] or reference['protocol'] not in ('rehearsal-v1', 'rehearsal-v2')
            or (timing['protocol'] == 'rehearsal-v2' and timing.get('planned_camera_count') != 2)
            or camera not in (1, 2)):
        raise ValueError('Use exports from the same rehearsal and camera.')
    questions = timing['phrase_questions']
    if not 1 <= turn <= len(questions):
        raise ValueError('Select a question by its one-based position.')
    question = questions[turn-1]
    if question['camera'] != camera:
        raise ValueError('The question used a different camera.')
    names = ('original', 'retry')
    marks = reference['marks']
    if [m['boundary'] for m in marks] != [f'{n} {end}' for n in names for end in ('start','end')]:
        raise ValueError('Four ordered reference marks are required.')
    times = [m['room_ms'] for m in marks]
    if not all(map(math.isfinite,times)) or any(a>=b for a,b in zip(times,times[1:])):
        raise ValueError('Reference times must increase.')
    draws = {r['frame']:r['draw_ms'] for r in timing['observations'][camera-1]}
    results = {}
    for i,name in enumerate(names):
        refs = [e for e in question.get('evidence',[]) if e['interval']==name]
        iou = None
        span = None
        a,b = times[2*i:2*i+2]
        if question['status']=='answered' and len(refs)==1:
            c,d = (draws.get(refs[0][k]) for k in ('first_frame','last_frame'))
            if all(isinstance(x,(int,float)) and math.isfinite(x) for x in (c,d)) and c<d:
                span = [c,d]
                iou = max(0,min(b,d)-max(a,c))/(max(b,d)-min(a,c))
        results[name] = dict(reference_ms=[a,b],cited_ms=span,iou=iou,passed=iou is not None and iou>=.70)
        phrase = reference.get('phrases',{}).get(name,{})
        cue = (phrase.get('cue_mark') or {}).get('room_ms')
        if cue is not None and (not isinstance(cue,(int,float)) or not math.isfinite(cue) or cue > b):
            raise ValueError('The observed cue must have a finite room time at or before the end mark.')
        if phrase:
            results[name].update(reviewer_dancer=phrase.get('dancer'),reviewer_cue=phrase.get('cue'),
                                 reference_start_minus_cue_ms=a-cue if cue is not None else None,
                                 cited_start_minus_cue_ms=span[0]-cue if cue is not None and span else None)
    report = dict(camera=camera,turn=turn,intervals=results,both_reach_070=all(r['passed'] for r in results.values()))
    if timing['protocol'] == 'rehearsal-v2':
        report['companion_evidence'] = companion_evidence(timing, question, pair_review)
    elif pair_review is not None:
        raise ValueError('The companion evidence gate applies to rehearsal-v2.')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('timing',type=Path)
    parser.add_argument('reference',type=Path)
    parser.add_argument('--turn',type=int,required=True)
    parser.add_argument('--pair-review', type=Path, help='Saved two-camera reviewer judgment for this turn.')
    args = parser.parse_args()
    pair_review = json.loads(args.pair_review.read_text()) if args.pair_review else None
    print(json.dumps(score(json.loads(args.timing.read_text()),json.loads(args.reference.read_text()),args.turn,pair_review),indent=2))
