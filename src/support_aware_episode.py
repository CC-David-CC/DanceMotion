"""Execute and measure one declared support-aware physical episode.

This is the shared extraction of the accepted Step50 per-trial wiring. The
experiment owns its plan, output directory, reference construction, aggregate
outcome, and publication. The existing native runner owns integration and
actual-state recording; the existing observer and metric modules own physical
measurements. There is no alternate solver, integrator, or state correction.
"""
from __future__ import annotations

from contextlib import ExitStack
import gzip
import hashlib
import math
from pathlib import Path


LEG_TRACKS = frozenset(side + '_' + part for side in ('left', 'right')
                       for part in ('hip', 'knee', 'ankle'))
SPINE_TRACKS = frozenset(('lumbar', 'thoracic'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def measurement_domains(reference):
    """Derive the existing measurement domains from authoritative target tracks.

The accepted lower-body observer requires the complete paired hip/knee/ankle
target. The relative chest observer requires both spine tracks. A partial target
for either measured system is outside this bounded executor; it must not quietly
lose a physical gate because an experiment used an unfamiliar group name.
"""
    specification = reference.specification()
    timeline = specification.get('timeline')
    require(isinstance(timeline, dict) and isinstance(timeline.get('tracks'), dict)
            and bool(timeline['tracks']), 'Missing declared named-joint timeline')
    tracks = set(timeline['tracks'])
    legs, spine = tracks & LEG_TRACKS, tracks & SPINE_TRACKS
    require(not legs or legs == LEG_TRACKS,
            'The lower-body observer requires all six declared leg tracks')
    require(not spine or spine == SPINE_TRACKS,
            'The relative-orientation observer requires both spine tracks')
    return frozenset(name for name, present in
                     (('lower_body', bool(legs)), ('relative_orientation', bool(spine)))
                     if present)


def run_episode(r, mj, np, *, model_xml, base_model, mapping, channels,
                initial, reference, label, duration_s, timestep_s, output_dir,
                collision_policy, com_reference_ground_alignment_z_m,
                combine_verdict, baseline=None):
    """Return one actual native trial receipt using the accepted execution path.

``baseline`` is either absent or the existing ``(accepted_trial, dense_rows)``
witness. It requires the full old native prefix, canonical bytes, and motion
verdict to reproduce. ``combine_verdict`` is the one existing
``whole_study.combine_verdict`` implementation supplied by the verified caller;
it is a dependency, not an experiment-selectable scoring option.

Every condition uses the same policy and metrics. Applicability is determined
by the reference's declared tracks, never a condition name or a caller flag.
The function writes only the unchanged native/observer streams in the supplied
new output directory; it does not publish an experiment report or rerun failures.
"""
    domains = measurement_domains(reference)
    specification = reference.specification()
    require(type(duration_s) in (int, float) and math.isfinite(duration_s)
            and duration_s > 0 and specification['timeline']['duration_s'] == duration_s,
            'Trial/reference clock mismatch')
    require(type(timestep_s) in (int, float) and math.isfinite(timestep_s)
            and timestep_s > 0, 'Invalid native integration timestep')
    require(isinstance(label, str) and label not in ('', '.', '..')
            and all(c.isascii() and (c.isalnum() or c in '_-.') for c in label),
            'Unsafe episode label')
    require(isinstance(model_xml, bytes) and bool(model_xml), 'Missing bound native model bytes')
    require(callable(combine_verdict), 'Missing accepted measurement composition')
    out = Path(output_dir)
    require(out.is_dir() and not out.is_symlink(), 'Use an existing ordinary episode output directory')

    tm = mj.MjModel.from_xml_string(model_xml.decode())
    tm.opt.timestep = timestep_s
    tb, tf = r.exp.bind_actuators(mj, np, tm, base_model, r.rig, r.profile, mapping, channels)
    prefix = None
    oldtrial = None
    if baseline is not None:
        require(isinstance(baseline, tuple) and len(baseline) == 2,
                'Baseline must contain the accepted trial and its dense native rows')
        oldtrial, rows = baseline
        require(oldtrial['completed'] is True and oldtrial['motion_verdict']['passed'] is True,
                'The baseline is not a completed accepted motion')
        require(oldtrial['timestep_s'] == timestep_s
                and abs(oldtrial['duration_s'] - duration_s) <= 1e-8,
                'Baseline and declared episode clocks differ')
        prefix = r.fm.PrefixCheck(rows, timestep_s, oldtrial['duration_s'])

    diagnostic = out / (label + '_observations.jsonl.gz')
    controller_path = out / (label + '_controller.jsonl.gz')
    with ExitStack() as stack:
        dr = stack.enter_context(diagnostic.open('xb'))
        dw = stack.enter_context(gzip.GzipFile(fileobj=dr, mode='wb', filename='', mtime=0))
        cr = stack.enter_context(controller_path.open('xb'))
        cw = stack.enter_context(gzip.GzipFile(fileobj=cr, mode='wb', filename='', mtime=0))
        ctl = r.bp.BalancePolicy(mj, tm, mapping, r.rig, reference, tb, tf,
                                 r.sp.derivatives, com_reference_ground_alignment_z_m, cw)
        floor = int(mj.mj_name2id(tm, mj.mjtObj.mjOBJ_GEOM, 'floor'))
        contacts = r.observer.ContactObserver(mj, np, tm, floor, collision_policy['enabled_pairs'])
        fall = r.fo.FallObserver(contacts, mj, np, mapping, r.rig.root, reference,
                                 prefix, r.control.CRITERIA, initial['root_position'][2], dw)
        observer = r.oldstudy.ObservedPolicy(fall, ctl)
        trial = r.exp.run_trial(mj, np, tm, mapping, r.rig, r.profile, r.pp, r.ground,
                                r.bridge, tb, tf, initial, reference, label, duration_s, True, out,
                                check_fall=False, contact_observer=observer, control_policy=ctl)

    trial['reference'] = reference.specification()
    trial['policy'] = r.bm.PROFILE['schema']
    trial['fall_events'] = fall.events.report(trial['duration_s'])
    trial['diagnostic_trace'] = {'file': diagnostic.name,
                                  'sha256': digest(diagnostic.read_bytes()),
                                  'states': trial['trace_samples']}
    trial['controller_metrics'] = ctl.summary()
    require(ctl.calls == trial['trace_samples'], 'Controller coverage incomplete')
    trial['controller_trace'] = {'file': controller_path.name,
                                  'sha256': digest(controller_path.read_bytes()),
                                  'states': ctl.calls}
    trial['independent_clearance'] = r.q37.audit_canonical(
        out, trial, r.rig, r.upper, r.surface, collision_policy, r.bridge)
    relative = r.tm.relative_probe(reference) if 'relative_orientation' in domains else None
    trial['motion_metrics'] = r.tm.analyze(mj, np, tm, out, trial, reference, tb,
                                           mapping, r.bridge, relative)
    verdict = r.tm.verdict(trial, trial['motion_metrics'], trial['independent_clearance'],
                            reference, r.mm.NOMINAL_LIMITS, relative)
    lower = None
    if 'lower_body' in domains:
        trial['lower_body_metrics'] = r.lm.analyze(out, trial, reference, r.bridge)
        lower = r.lm.verdict(trial, trial['lower_body_metrics'], reference)
        trial['lower_body_verdict'] = lower
    trial['motion_verdict'] = combine_verdict(verdict, lower, trial['fall_events'])
    quality = r.fm.outcomes(trial, trial['fall_events'], trial['independent_clearance'])
    quality['recording_is_a_successful_declared_motion'] = quality.pop('recording_is_a_successful_bend')
    trial['observation_quality'] = quality
    if prefix is not None:
        trial['prefix_reproduction'] = prefix.report()
        require(trial['prefix_reproduction']['passed']
                and trial['canonical_sha256'] == oldtrial['canonical_sha256'],
                'Accepted recording did not reproduce')
        require(trial['motion_verdict'] == oldtrial['motion_verdict'],
                'Accepted motion verdict changed')
    return trial
