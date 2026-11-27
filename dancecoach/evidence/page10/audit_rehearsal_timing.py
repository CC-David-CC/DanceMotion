"""Score a rehearsal timing export, or reproduce the two saved simulation audits."""
import argparse
import hashlib
import json
import math
from pathlib import Path

here = Path(__file__).resolve().parent


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def camera_result(log, index):
    rows = log['observations'][index]
    summaries = log.get('camera_summary') or []
    summary = summaries[index] if index < len(summaries) else None
    counts = log.get('incoming_at_export') or []
    incoming = counts[index] if index < len(counts) else None
    bounds = [r['available_ms'] - r['draw_ms'] + r['clock_error_ms'] for r in rows
              if all(finite(r.get(k)) for k in ('available_ms','draw_ms','clock_error_ms'))
              and r['clock_error_ms'] >= 0]
    fresh = sum(0 <= bound <= 1500 for bound in bounds)
    result = dict(camera=index+1,incoming=incoming,timed=len(bounds),within_limit=fresh,passed=False)
    if incoming is None:
        return dict(result,reason='Server sequence count unavailable.')
    if incoming == 0 and not rows and not summary:
        return dict(result,reason='Planned camera received zero frames.')
    frames = [r.get('frame') for r in rows]
    if (type(incoming) is not int or incoming <= 0 or not isinstance(summary,dict)
            or not all(type(f) is int and 1 <= f <= incoming for f in frames)
            or frames != sorted(set(frames))
            or any(summary.get(k) != v for k,v in dict(server_sequence_through=incoming,
                   frames_retrieved=len(rows),timed_estimates=len(bounds),within_1500_ms=fresh).items())):
        return dict(result,reason='Freshness counts could not be verified against retained observations.')
    result['passed'] = len(bounds) >= 30 and fresh >= .95*incoming
    return result


def score(path):
    path = path.resolve()
    raw = path.read_bytes()
    log = json.loads(raw)
    planned = log.get('planned_camera_count')
    if type(planned) is not int or planned not in (1,2):
        raise ValueError('A planned camera count of one or two is required to score the rehearsal.')
    cameras = [camera_result(log,i) for i in range(planned)]
    answers = []
    for turn in log['phrase_questions']:
        delay = turn.get('laptop_question_to_reply_ms') if turn['status']=='answered' else None
        answers.append(dict(turn_id=turn.get('turn_id'),status=turn['status'],delay_ms=delay,
                            cancel_reason=turn.get('cancel_reason'),elapsed_to_cancel_ms=turn.get('elapsed_to_cancel_ms'),
                            elapsed_to_failure_ms=turn.get('elapsed_to_failure_ms'),
                            passed=turn['status']=='answered' and finite(delay) and 0<=delay<=8000,
                            evidence=turn.get('evidence',[])))
    return dict(source=str(path.relative_to(here)) if path.is_relative_to(here) else path.name,
                sha256=hashlib.sha256(raw).hexdigest(),sensor_exposure_latency=log['sensor_exposure_latency'],
                cameras=cameras,answers=answers,timing_gates_passed=bool(answers and
                    all(c['passed'] for c in cameras) and all(a['passed'] for a in answers)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('timing_export',type=Path,nargs='?')
    args=parser.parse_args()
    if args.timing_export:
        print(json.dumps(score(args.timing_export),indent=2))
    else:
        report={}
        for sample in ('one-phone-rehearsal','two-phone-wrist-review'):
            metadata=json.loads((here/(sample+'-browser.json')).read_text())
            report[sample]=score(here/metadata['timing_file'])
        (here/'simulated-rehearsal-timing-audit.json').write_text(json.dumps(report,indent=2)+'\n')
        for name,r in report.items():
            print(name,r['cameras'],r['timing_gates_passed'])
