"""Recheck capture, nearest-hit records, reference indices, and temporal presentation."""
from __future__ import annotations
import argparse
from dm61_common import *
from dm61_capture import verify_batch
from dm61_measure import recheck_measurements
from dm61_catalog import joined_catalog, check_catalog, witness_timeline


def verify(root, write=False, *, bundle=None):
    package_check(); checkpoint(root)
    for rel in (WORK + '/failure.json', 'data/' + CAPTURE + '/failure.json'):
        require(not safe(root, rel, False).exists(), 'Failure artifacts must be preserved, not relabeled success')
    require(read(root, WORK + '/plan.json') == plan(root), 'Plan changed')
    modules = bind(root); data = accepted(root, modules)
    ann, capture = verify_batch(root, modules, data, bundle)
    measurements = recheck_measurements(root, data, modules, ann)
    cat = joined_catalog(root, data, modules)
    counts, trace = check_catalog(root, cat, data, modules)
    timeline = witness_timeline(root, cat, data, modules)
    docs = {'observations': cat.observations, 'supervision': cat.supervision,
            'artifacts': {'schema': 'dancemotion.artifact_registry.v1', 'items': cat.assets},
            'reader_trace': trace, 'witness_timeline': timeline}
    for name, value in docs.items():
        rel = WORK + '/' + name + '.json'
        if write: publish(safe(root, rel, False), value)
        else: require(read(root, rel) == value, 'Changed output: ' + rel)
    from dm61_review import render_page
    html = render_page(root, cat, data, modules, timeline)
    for rel, raw in ((VIEW + '/index.html', html), (VIEW + '/review.js', safe(HERE, 'review.js').read_bytes())):
        if write: publish(safe(root, rel, False), raw)
        else: require(safe(root, rel).read_bytes() == raw, 'Changed review file: ' + rel)
    checkpoint(root)
    hashes = {p.relative_to(root).as_posix(): sha(safe(root, p.relative_to(root).as_posix()))
              for folder in (WORK, VIEW, 'data/' + CAPTURE, 'renders/' + CAPTURE)
              for p in safe(root, folder, False).rglob('*')
              if p.is_file() and p.relative_to(root).as_posix() != WORK + '/report.json'}
    report = {'schema':'dancemotion.step61.cross_person_sequence.v1','status':'CROSS_PERSON_OCCLUSION_SEQUENCE_VERIFIED',
              'counts':counts, 'capture_verification':capture, 'output_sha256':hashes,
              'camera_request_sha256':sha(safe(root, REQUEST)),
              'witness_changes':[{k:v for k,v in w.items() if k != 'sampled_runs'} for w in timeline['witnesses']],
              'source_replacements':[], 'sources_unchanged':True, 'original_blend_saved':False,
              'physics_steps':0, 'geometry_tolerance_m':1e-6, 'projection_tolerance_px':.002,
              'surface_endpoint_tolerance_m':1e-7, 'exposure_interpolation':'none', 'learned_inference':False,
              'verification':'New view rays recomputed from hash-bound copied Blender meshes using the unchanged Step54/59 intersector.',
              'limitations':['25 sampled instants, not continuous visibility or exact transition-time measurement.',
                  'Sparse material points, not dense masks or anatomical visibility fractions.',
                  'Truth-informed path and fixed witness selection, not held-out learned performance.',
                  'Grouping, full pose, camera calibration and correspondence are supervisor truth, not learned fusion.',
                  'Two previously qualified performances; no new physical interaction or choreography.',
                  'Playback smoothness and visual acceptance remain local operator checks.']}
    if write: publish(safe(root, WORK + '/report.json', False), report)
    else: require(read(root, WORK + '/report.json') == report, 'Saved report differs from recheck')
    print('CROSS_PERSON_OCCLUSION_SEQUENCE_VERIFIED', flush=True)
    print('Images: 125 | 22 new + 103 reused | Streams: 5 | Samples: 25 | New surface rays: 18216', flush=True)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--project', default='.'); p.add_argument('--check-only', action='store_true')
    a = p.parse_args(); verify(Path(a.project).expanduser().resolve(), not a.check_only)
