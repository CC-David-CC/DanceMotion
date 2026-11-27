#!/usr/bin/env python3
"""Read-only replay of a recorded Step 36 trial, including failed holds.
No integration, training, force injection, model-file editing or scene saves.
"""
import argparse
import bisect
import gzip
import math
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
from bind_existing import bind, ordinary



def completed_report(out, bridge):
    """A failed run has diagnostics, not a completed replay receipt."""
    path = out/'report.json'
    if not path.is_file():
        failure = out/'failure.json'
        if failure.is_file():
            detail = bridge.strict_json(failure.read_bytes())
            raise ValueError('This experiment stopped before completion: '+str(detail.get('error', 'unknown error'))+
                             '. No complete experiment recording is available. Keep the failure files and use the repaired fresh output name.')
        raise ValueError('No completed experiment report at '+str(path)+
                         '. Run the experiment first; replay only after the experiment completion marker.')
    report = bridge.strict_json(path.read_bytes())
    bridge.require(report.get('status') in ('POSTURE_HOLD_EXPERIMENT_COMPLETE',
                                          'MOVING_TARGET_EXPERIMENT_COMPLETE')
                   and report.get('actuation_status') == 'MUJOCO_ACTUATION_VERIFIED',
                   'No complete experiment receipt')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', default='.')
    p.add_argument('--output-name', default='mujoco_step36')
    p.add_argument('--trial', default='hold_1000hz',
                   help='Trial label present in the completed recording report')
    p.add_argument('--speed', type=float, default=1.)
    args = p.parse_args()
    root = Path(args.project).resolve()
    bridge, *_ = bind(root)
    require = bridge.require
    require(math.isfinite(args.speed) and 0 < args.speed <= 2., 'Playback speed must be in (0,2]')
    require(args.output_name and all(x.isalnum() or x in '_-.' for x in args.output_name)
            and args.output_name not in ('.','..'), 'Unsafe output name')
    out = ordinary(root, 'data/'+args.output_name)
    report = completed_report(out, bridge)
    trials = [x for x in report['trials'] if x['label'] == args.trial]
    require(len(trials) == 1, 'Missing/duplicate recorded trial')
    trial = trials[0]
    require(args.trial and args.trial not in ('.','..') and
            all(c.isascii() and (c.isalnum() or c in '_-.') for c in args.trial), 'Unsafe trial name')
    require(trial['trace_file'] == args.trial+'.jsonl.gz', 'Unexpected trace name')
    require(report['model_file'] == 'actuated_model.xml', 'Unexpected model filename')
    xml = ordinary(root, 'data/'+args.output_name+'/actuated_model.xml').read_bytes()
    raw = ordinary(root, 'data/'+args.output_name+'/'+trial['trace_file']).read_bytes()
    require(bridge.digest(xml) == report['model_sha256'] and bridge.digest(raw) == trial['trace_sha256'],
            'Model/trace changed after recording')
    rows = [bridge.strict_json(line) for line in gzip.decompress(raw).splitlines()]
    import mujoco as mj
    import mujoco.viewer
    require(mj.__version__ == bridge.MUJOCO_VERSION and mj.mj_versionString() == bridge.MUJOCO_VERSION,
            'Use the accepted engine version')
    model = mj.MjModel.from_xml_string(xml.decode())
    model.opt.timestep = trial['timestep_s']
    model.opt.disableflags = trial['model_disableflags']
    data = mj.MjData(model)
    require(len(rows) == trial['integration_steps']+1 and len(rows) == trial['trace_samples'],
            'Trace coverage differs from report')
    times = [r['time_seconds'] for r in rows]
    require(times[0] == 0 and all(a < b for a,b in zip(times,times[1:]))
            and abs(times[-1]-trial['duration_s']) < 1e-10, 'Trace clock mismatch')
    for i,row in enumerate(rows):
        require(abs(row['time_seconds']-i*trial['timestep_s']) < 1e-8 and
                len(row['qpos']) == model.nq and len(row['qvel']) == model.nv and len(row['ctrl']) == model.nu
                and all(math.isfinite(x) for x in row['qpos']+row['qvel']+row['ctrl']), 'Invalid native trace state')
    verdict = trial.get('motion_verdict') or trial['posture_hold']
    if trial.get('motion_verdict') is not None:
        print('MOVING_TARGET_REPLAY_OUTCOME:', trial['motion_verdict']['status'], flush=True)
    print(f'STEP36_REPLAY_READY {args.trial}; declared_checks_passed={verdict["passed"] if verdict else "not_applicable"}', flush=True)
    if verdict:
        print('Failed criteria:', verdict['failed_checks'], flush=True)
    print('Recorded mechanics, not a second simulation. Close the window to finish.', flush=True)
    with mj.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0.,0.,.95]
        viewer.cam.distance = 3.5
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -15
        start = time.monotonic()
        while viewer.is_running():
            elapsed = (time.monotonic()-start) % (times[-1]/args.speed+1.)
            t = min(times[-1], max(0., (elapsed-.5)*args.speed))
            row = rows[max(0, bisect.bisect_right(times,t)-1)]
            with viewer.lock():
                data.qpos[:] = row['qpos']
                data.qvel[:] = row['qvel']
                data.ctrl[:] = row['ctrl']
                data.time = row['time_seconds']
                mj.mj_forward(model, data)
            viewer.sync()
            time.sleep(1/60)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit('STEP36_REPLAY_STOP: '+str(error)) from None
