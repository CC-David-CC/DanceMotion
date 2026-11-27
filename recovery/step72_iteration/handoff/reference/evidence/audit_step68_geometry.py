#!/usr/bin/env python3
"""Audit the actual Step68 return without pretending omitted .blend bytes exist.

The retained native evidence is copied mesh data, not a new Blender execution.
This invokes existing pure geometry/reader functions on those bytes and the
genuine earlier PNG/annotation/source returns. No binding function is patched.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
import time


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes(), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def require(value, message):
    if not value:
        raise AssertionError(message)


def exact(left, right, label):
    require(encoded(left) == encoded(right), label)


def numerical_difference(left, right):
    if type(left) in (int, float) and type(right) in (int, float):
        require(math.isfinite(left) and math.isfinite(right), 'Non-finite numeric result')
        return abs(left - right)
    if isinstance(left, dict):
        require(set(left) == set(right), 'Different numeric-tree keys')
        return max((numerical_difference(left[key], right[key]) for key in left), default=0)
    if isinstance(left, list):
        require(len(left) == len(right), 'Different numeric-tree sequence lengths')
        return max((numerical_difference(a, b) for a, b in zip(left, right)), default=0)
    require(type(left) is type(right) and left == right, 'Different categorical result')
    return 0


def summarize_coverage(frame, actual, plan, fixed, moving):
    by_camera = {view['camera_id']: actual['views'][view['id']] for view in frame['views']}
    exposed = {camera: {sid for sid, record in value['surface_samples'].items()
                        if record['state'] == 'exposed_sample'} for camera, value in by_camera.items()}
    fixed_points = set().union(*(exposed[camera] for camera in fixed))
    all_points = fixed_points | exposed[moving]
    unsupported = set(plan['samples']) - all_points
    unresolved = {sid for sid in unsupported if any(
        value['surface_samples'][sid]['state'] == 'boundary_unresolved' for value in by_camera.values())}
    unsupported_by_part = Counter(plan['samples'][sid]['object_part'] for sid in unsupported)
    unsupported_states = Counter()
    for sid in unsupported:
        state_set = tuple(sorted({value['surface_samples'][sid]['state'] for value in by_camera.values()}))
        unsupported_states['|'.join(state_set)] += 1
    return {
        'source_frame': frame['truth']['source_frame'],
        'timestamp_s': frame['truth']['time_seconds'],
        'world_sample_id': frame['world_id'],
        'material_samples': len(plan['samples']),
        'single_view_exposed': {camera: len(points) for camera, points in sorted(exposed.items())},
        'fixed_four_exposed': len(fixed_points),
        'all_five_exposed': len(all_points),
        'moving_only_exposed': len(exposed[moving]),
        'new_points_from_moving_view': len(exposed[moving] - fixed_points),
        'all_five_unsupported': len(unsupported),
        'all_five_boundary_unresolved_among_unsupported': len(unresolved),
        'all_five_unsupported_by_object_part': dict(sorted(unsupported_by_part.items())),
        'all_five_unsupported_state_sets': dict(sorted(unsupported_states.items())),
        'denominator': '414 sparse primitive material addresses; not body surface area or anatomical visibility',
    }


def audit(project, output):
    started = time.monotonic()
    project = project.resolve()
    package = project / 'tools/exposure_step68'
    sys.path.insert(0, str(package))
    import dm68_common as common
    import dm68_verify as verify
    import dm68_catalog as catalog_module

    require('bpy' not in sys.modules and 'mujoco' not in sys.modules,
            'This audit must not import a native simulation or rendering engine')
    common.package_check(package)
    modules = common.bind_modules(project)
    # This function verifies ordinary source/annotation/PNG bytes only. It
    # explicitly records native-file hashes from genuine earlier receipts.
    rebuilt_plan = common.build_plan(project, modules)
    exact(rebuilt_plan, common.read(project, common.WORK + '/plan.json'), 'Stored experiment plan differs')
    report = common.read(project, common.WORK + '/report.json')
    g, measure = modules['dm54_geometry'], modules['dm59_measure']
    cases = []
    maximum_numeric_difference = 0
    all_worlds, all_observations = set(), set()
    totals = Counter()

    for name in common.CASE_NAMES:
        case = common.case_spec(project, name)
        source = common.read(project, case['source'])
        expected_counts = verify.measurement_counts(case, source)
        captures = [{'annotation_path': case[part + '_annotation'],
                     'annotations': common.read(project, case[part + '_annotation'])}
                    for part in ('fixed', 'moving')]
        summary = common.read(project, case['work'] + '/measurements.json')
        require(summary['schema'] == 'dancemotion.step68.native_measurement.v1'
                and summary['status'] == 'NEW_MOTION_NATIVE_EVIDENCE_WRITTEN'
                and summary['case'] == name, 'Wrong native-measurement receipt')
        require(summary['blender_version'] == '5.0.1' and summary['semantics'] == measure.SEMANTICS,
                'Reported native version/semantics changed')
        require(summary['source_frames'] == case['source_frames']
                and [s['source_frame'] for s in summary['samples']] == case['source_frames'],
                'Incomplete native sample inventory')
        require(summary['new_rgb_images_in_measurement_pass'] == summary['simulation_steps'] == 0
                and summary['animation_rebuilt'] is False and summary['native_scene_saved'] is False
                and summary['measurement_added_camera_objects'] == 0 and summary['learned_inference'] is False,
                'Wrong measurement scope')
        for filename, hash_key in [('surface_plan.json', 'surface_plan_sha256'),
                                    ('native_controls.json', 'native_controls_sha256')]:
            require(file_hash(project / case['work'] / filename) == summary[hash_key], 'Evidence hash changed')
        native_controls = common.read(project, case['work'] + '/native_controls.json')
        modules['dm59_verify'].check_controls(native_controls)
        room = summary['room']
        require(room['status'] == 'BOX_STAGE_NATIVE_VERIFIED' and room['room_surfaces_checked'] == 6
                and room['perspective_projection_checks'] == expected_counts['original_fixed_room_projection_checks']
                and room['projection_tolerance_px'] == modules['capture_core'].PROJECTION_TOLERANCE_PX == .002
                and 0 <= room['maximum_projection_error_px'] <= .002,
                'Returned fixed-room audit receipt changed')
        capsules = modules['surface_geometry'].body_capsules(modules['kinematics'].make_dancer())
        registry = g.registry_for(case['actor_ids'], capsules, source['stage'])
        exact(summary['registry'], registry, 'Wrong copied mesh registry')
        material_plan = common.read(project, case['work'] + '/surface_plan.json')
        require(material_plan['surface_endpoint_tolerance_m'] == measure.SURFACE_TOLERANCE_M == 1e-7,
                'Changed material endpoint tolerance')
        require(Counter(s['owner_id'] for s in material_plan['samples'].values()) == Counter({'dancer_001': 414}),
                'Incomplete material addresses')
        identity = modules['dm65_catalog'].identity_rows(source, captures, modules)
        frames = {row['truth']['source_frame']: row for row in identity['frames']}
        require(sorted(frames) == case['source_frames'], 'Wrong source/world join')
        joints, surfaces = Counter(), Counter()
        domains, coverage = {}, []
        material_fingerprint = None
        mesh_counts = []
        per_camera_states = defaultdict(Counter)
        per_part_states = defaultdict(Counter)
        mesh_sha256 = {}
        evidence_sha256 = {}

        for index, sample in enumerate(summary['samples'], 1):
            f = sample['source_frame']
            frame = frames[f]
            require(frame['world_id'] not in all_worlds, 'Source episodes merged')
            all_worlds.add(frame['world_id'])
            for view in frame['views']:
                require(view['observation_id'] not in all_observations, 'Duplicate observation identity')
                all_observations.add(view['observation_id'])
            require(sample['mesh_file'] == f'{case["work"]}/meshes_{f:06d}.json.gz'
                    and sample['evidence_file'] == f'{case["work"]}/evidence_{f:06d}.json',
                    'Unexpected evidence path')
            for kind, hashes in [('mesh', mesh_sha256), ('evidence', evidence_sha256)]:
                path = sample[kind + '_file']
                hashes[path] = file_hash(project / path)
                require(hashes[path] == sample[kind + '_sha256'], 'Changed copied evidence bytes')
            evidence = modules['dm59_common'].load_mesh(project / sample['mesh_file'])
            modules['dm59_verify'].check_sample(
                sample, evidence, verify.frame_native_reference(frame), registry, modules)
            verify.check_capture_geometry(frame, g.snapshot_from_evidence(evidence), sample['opaque_materials'], case)
            if material_fingerprint is None:
                material_fingerprint = sample['opaque_materials']
            exact(sample['opaque_materials'], material_fingerprint, 'Opaque profile changed over sampled time')
            exact(sample['lighting_audit'], room['lighting_check'], 'Lighting receipt changed over sampled time')
            if index == 1:
                exact(measure.surface_plan(evidence, registry), material_plan,
                      'Material sampling plan does not reproduce from first copied native mesh')
            geometry = g.world_geometry(evidence, registry)
            # world_geometry revalidates complete native tessellation coverage.
            mesh_counts.append({'source_frame': f, 'objects': len(evidence['objects']),
                                'mesh_objects': len(registry), 'vertices': len(geometry['vertices']),
                                'triangles': len(geometry['triangles'])})
            domain = {view['camera_id']: modules['dm62_domain'].measure_domain(geometry, view['camera'])
                      for view in frame['views']}
            verify.check_camera_domains(domain, case)
            g.close_records(sample['camera_domains'], domain)
            domains[str(f)] = domain
            # Actual returned mesh geometry, same inherited intersection code;
            # this is an independent process, not an independent ray algorithm.
            expected = measure.measure_frame(frame, frame['views'], evidence, material_plan, modules)
            actual = common.read(project, sample['evidence_file'])
            g.close_records(actual, expected)
            maximum_numeric_difference = max(maximum_numeric_difference,
                                             numerical_difference(actual, expected))
            joint_counts, surface_counts = verify.record_counts(frame, actual, material_plan, measure.STATES)
            joints.update(joint_counts)
            surfaces.update(surface_counts)
            for view in actual['views'].values():
                for sid, record in view['surface_samples'].items():
                    per_camera_states[view['camera_id']][record['state']] += 1
                    per_part_states[material_plan['samples'][sid]['object_part']][record['state']] += 1
            coverage.append(summarize_coverage(frame, actual, material_plan, common.FIXED, common.MOVING))
            print(f'AUDIT_STEP68_RAYS case={name} sample={index}/6 frame={f}', flush=True)

        require(sum(joints.values()) == expected_counts['joint_queries']
                and sum(surfaces.values()) == expected_counts['surface_queries'], 'Query totals differ')
        counts = {**expected_counts, 'joint_first_surface_counts': dict(joints),
                  'surface_exposure_counts': {state: surfaces[state] for state in measure.STATES},
                  'recheck': 'separate ordinary-Python process from native extraction; inherited intersector, not an independent ray algorithm'}
        case_report = next(row for row in report['cases'] if row['name'] == name)
        exact(counts, case_report['counts'], 'Saved report counts differ from recomputed rays')
        stored_domains = common.read(project, case['work'] + '/camera_domains.json')
        exact(stored_domains, domains, 'Stored camera-domain table differs')

        # No omitted .blend bytes are required by the unchanged Catalog reader.
        catalog, store, supervisor, proof = catalog_module.audit_catalog(
            project, case, source, captures, summary, material_plan, modules)
        exact(proof, common.read(project, case['work'] + '/catalog_proof.json'),
              'Saved exhaustive subset proof differs from actual reader outputs')
        exact(catalog.observations, common.read(project, case['work'] + '/observations.json'),
              'Published observation registry differs')
        exact(catalog.supervision, common.read(project, case['work'] + '/supervision.json'),
              'Published supervision differs')
        exact({'schema': 'dancemotion.artifact_registry.v1', 'items': catalog.assets},
              common.read(project, case['work'] + '/artifacts.json'), 'Published asset registry differs')
        totals.update({'world_timestamps': 6, 'images_reused': 30, 'joint_queries': sum(joints.values()),
                       'surface_queries': sum(surfaces.values()), 'native_mesh_snapshots': 6,
                       'camera_subset_checks': proof['subset_count'], 'timestamped_joint_targets': 192})
        cases.append({
            'case': name, 'status': 'COPIED_MESH_RAYS_AND_CATALOG_RECOMPUTED',
            'counts': counts, 'catalog_subset_count': proof['subset_count'],
            'catalog_proof_sha256': file_hash(project / case['work'] / 'catalog_proof.json'),
            'material_plan_sha256': summary['surface_plan_sha256'],
            'mesh_sha256': mesh_sha256, 'evidence_sha256': evidence_sha256,
            'mesh_counts': mesh_counts,
            'per_camera_surface_state_counts': {camera: {state: values[state] for state in measure.STATES}
                                                for camera, values in sorted(per_camera_states.items())},
            'per_object_part_surface_state_counts': {part: {state: values[state] for state in measure.STATES}
                                                     for part, values in sorted(per_part_states.items())},
            'coverage': coverage,
            'camera_domains_all_full': True,
            'source_episode_id': identity['episode_id'], 'lineage_tokens': identity['lineage_tokens'],
            'split_assignment': 'unassigned',
        })
        print(f'AUDIT_STEP68_CATALOG case={name} subsets={proof["subset_count"]}', flush=True)

    require(len(all_worlds) == 12 and len(all_observations) == 60, 'Two-case identity inventory differs')
    exact(dict(totals), report['counts'], 'Aggregate report totals differ')
    common.recheck(project, common.checkpoint()['files'])
    common.package_check(package)
    imported = common.check_imported_sources(project)
    require('bpy' not in sys.modules and 'mujoco' not in sys.modules, 'Unexpected native engine import')
    all_coverage = [row for case in cases for row in case['coverage']]
    result = {
        'schema': 'dancemotion.step68.return_copied_geometry_audit.v1',
        'status': 'STEP68_RETURN_COPIED_GEOMETRY_AND_READER_VERIFIED',
        'counts': dict(totals), 'cases': cases,
        'maximum_absolute_numeric_ray_record_difference': maximum_numeric_difference,
        'all_five_exposed_range': [min(row['all_five_exposed'] for row in all_coverage),
                                  max(row['all_five_exposed'] for row in all_coverage)],
        'fixed_four_exposed_range': [min(row['fixed_four_exposed'] for row in all_coverage),
                                    max(row['fixed_four_exposed'] for row in all_coverage)],
        'moving_new_point_contributions_across_world_samples': sum(row['new_points_from_moving_view'] for row in all_coverage),
        'all_five_unsupported_range': [min(row['all_five_unsupported'] for row in all_coverage),
                                      max(row['all_five_unsupported'] for row in all_coverage)],
        'all_five_unresolved_among_unsupported_range': [min(row['all_five_boundary_unresolved_among_unsupported'] for row in all_coverage),
                                                       max(row['all_five_boundary_unresolved_among_unsupported'] for row in all_coverage)],
        'ordinary_source_checkpoint_files_rechecked': len(common.checkpoint()['files']),
        'imported_scientific_source_sha256': imported,
        'source_episodes': 2, 'related_source_groups': 1,
        'native_blend_files_opened': 0, 'native_executions': 0,
        'images_rendered': 0, 'physics_steps': 0, 'learned_inference': False,
        'visual_approval_granted': False, 'training_approved': False,
        'scope': [
            'Recomputed all material and joint rays from the actual returned evaluated mesh bytes.',
            'Exact original fixed/moving image-witness, native-calibration, source-state and Catalog/reference binding.',
            'Recomputed all 384 camera subsets, including empty inputs, preserving complete 32-joint targets.',
            'Same inherited ray algorithm in a separate ordinary-Python process; not an independent intersector.',
            'Native .blend files were omitted from the return; their actual bytes were not reopened or rehashed here.',
            'The complete verify_measurements/verify_capture_state wrappers were not called or patched.',
            '414 samples per world are sparse primitive addresses, not exterior skin area, body visibility or anatomical joint observability.',
            'Two related arm-composition episodes; no independent train/test family, model training or visual approval.',
        ],
        'elapsed_seconds': time.monotonic() - started,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as f:
        json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')
    print(result['status'], flush=True)
    print('AUDIT_REPORT', output, 'SHA256', file_hash(output), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    audit(args.project, args.output)
