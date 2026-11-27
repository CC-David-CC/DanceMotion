#!/usr/bin/env python3
"""Exercise Step64 catalog/witness checks on an explicitly constructed fixture.

No native execution, new pixels, ray recomputation, or review page is involved.
"""
from __future__ import annotations
import argparse
import copy
from pathlib import Path
import sys

from integration import load, module_bindings, write, PATHS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference-project', required=True, type=Path)
    p.add_argument('--package', required=True, type=Path)
    p.add_argument('--constructed-project', required=True, type=Path)
    p.add_argument('--result', required=True, type=Path)
    args = p.parse_args()
    sys.dont_write_bytecode = True
    root = args.constructed_project.resolve()
    marker = load(root / 'CONSTRUCTED_OFFLINE_FIXTURE.json')
    assert marker['status'] == 'CONSTRUCTED_OFFLINE_FIXTURE' and marker['native_execution'] is False
    modules, adapter = module_bindings(args.reference_project.resolve(), args.package.resolve())
    from dm64_review import validate_witnesses
    source = load(root / PATHS['source'])
    annotations = load(root / PATHS['annotation'])
    summary = load(root / PATHS['measurements'])
    material = load(root / PATHS['plan'])
    design = load(args.package / 'design.json')
    measurements = {row['source_frame']: load(root / row['evidence_file']) for row in summary['samples']}
    witnesses = validate_witnesses(design, material, measurements)
    catalog, store, supervisor = adapter.build_catalog(root, source, annotations, modules, summary, PATHS)
    proof = adapter.audit_catalog(catalog, store, supervisor, design)
    assert proof['subset_count'] == 48 and proof['permutations_checked'] == 195
    assert proof['observation_count'] == 12 and proof['frame_count'] == 3
    assert witnesses['locked_observation_records'] == 24
    assert witnesses['locked_state_checks'] == witnesses['locked_first_owner_checks'] == 24
    # This exact new-module path must reject a wrong owner for the same material
    # sample rather than substituting another sample that happens to work.
    wrong = copy.deepcopy(measurements)
    first = design['witnesses'][0]['sample_id']
    target = next(v for v in wrong[701]['views'].values() if v['camera_id'] == 'room_NE')
    target['surface_samples'][first]['hit']['owner_id'] = 'dancer_001'
    try:
        validate_witnesses(design, material, wrong)
    except ValueError:
        mismatch_rejected = True
    else:
        raise AssertionError('Wrong frozen first owner was accepted')
    result = {
        'schema': 'dancemotion.step64.constructed_catalog_test.v1',
        'status': 'CONSTRUCTED_CATALOG_AND_LOCKED_WITNESS_CHECKS_PASSED',
        'native_execution': False, 'new_rgb_renders': 0, 'review_html_created': False,
        'camera_subsets_including_empty': proof['subset_count'],
        'ordered_selections_including_empty': proof['permutations_checked'],
        'sensor_input_fields': proof['sensor_input_fields'],
        'locked_material_samples': witnesses['locked_material_sample_count'],
        'locked_per_camera_records': witnesses['locked_observation_records'],
        'locked_state_checks': witnesses['locked_state_checks'],
        'locked_first_owner_checks': witnesses['locked_first_owner_checks'],
        'wrong_frozen_first_owner_rejected': mismatch_rejected,
        'rejected_invalid_selections': proof['rejected_invalid_selections'],
        'lineage_tokens': proof['lineage_tokens'],
        'split_assignment': proof['split_assignment'],
        'limitations': [
            'Geometry is the constructed fixture documented in CONSTRUCTED_OFFLINE_FIXTURE.json.',
            'Old PNG bytes only exercise sensor-input delivery; they do not depict this derived scene.',
            'Passing these Python contracts does not establish fresh native extraction or rendered appearance.'
        ]
    }
    write(args.result.resolve().parent, args.result.name, result)
    print(result['status'])
    print('48 subsets; 195 ordered selections; 24 locked records; 48 state/owner assertions')


if __name__ == '__main__':
    main()
