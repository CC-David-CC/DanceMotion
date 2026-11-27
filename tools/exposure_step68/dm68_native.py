"""Copy original Step67 native meshes and measure existing five-camera views.

No recording import, scene build, render, save, simulation, or new capture-camera
object occurs. The moving view uses its actual stored native calibration.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import traceback

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dm68_common import *
from dm68_verify import (measurement_counts, check_capture_geometry,
                         check_camera_domains, record_counts)


def run(root, name):
    root = Path(root).expanduser().resolve()
    require(root.is_dir() and HERE == root / PACKAGE, 'Run the installed Step68 package inside its project')
    package_check(HERE)
    cp = checkpoint()
    recheck(root, cp['files'])
    case = case_spec(root, name)
    work = case['work']
    require(safe(root, work, exists=False).is_dir(), 'The runner must create the case evidence directory')
    output_names = ['native_controls.json', 'surface_plan.json', 'measurements.json', 'native_failure.json']
    output_names += [f'{prefix}_{f:06d}{suffix}' for f in case['source_frames']
                     for prefix, suffix in (('meshes', '.json.gz'), ('evidence', '.json'))]
    for output in output_names:
        require(not safe(root, work + '/' + output, exists=False).exists(),
                'Preserve existing native output: ' + work + '/' + output)
    modules = bind_modules(root)
    source, captures, _, bundles, joined = verify_capture_state(root, case, modules)
    expected_counts = measurement_counts(case, source)
    frames = {row['truth']['source_frame']: row for row in joined['frames']}
    require(sorted(frames) == case['source_frames'], 'Native sample inventory differs from captured world states')
    bundle = bundles[0]
    require(bundle['blend_relative'] == case['blend'] and bundle['source_relative'] == case['source'],
            'Wrong original native scene bundle')
    bound = measurement_input_bindings(root, case, captures)
    require(case['blend'] in bound, 'Original native file is not hash-bound')
    recheck(root, bound)
    core, g, native = (modules[key] for key in ('capture_core', 'dm54_geometry', 'dm54_native'))
    measure = modules['dm59_measure']
    import bpy
    require(bpy.app.version_string == '5.0.1', 'Use the accepted Blender 5.0.1')
    print('STEP68_NATIVE_CONTROLS case=' + name, flush=True)
    controls = native.native_controls(bpy, core)
    modules['dm59_verify'].check_controls(controls)
    publish(root / work / 'native_controls.json', controls)
    print('STEP68_LOAD_EXISTING_ANIMATION_NO_RENDER case=' + name, flush=True)
    bpy.ops.wm.open_mainfile(filepath=str(safe(root, case['blend'])), load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    inspect, capture = modules['inspection_scene'], modules['capture']
    settings = captures[0]['annotations']['render_settings']
    size = settings['resolution']
    fixed = inspect.read_saved_inspection_metadata(scene, bundle['plan'], bundle['source_relative'],
                                                   bundle['report']['source_sha256'], True)
    require(fixed == bundle['report']['fixed_cameras'], 'Original native camera inventory changed')
    require(capture.configure_render(scene, size) == settings, 'Original image interpretation changed')
    rig = modules['kinematics'].make_dancer()
    capsules = modules['surface_geometry'].body_capsules(rig)
    actors = inspect.rebind_actors(bpy, case['actor_ids'], capsules)
    registry = g.registry_for(case['actor_ids'], capsules, source['stage'])
    room = modules['stage_scene'].verify_stage_loaded(bpy, {**source, 'frames': bundle['selected']})
    room = {key: value for key, value in room.items() if key != 'limitations'}
    summary = {'schema': 'dancemotion.step68.native_measurement.v1',
               'status': 'NEW_MOTION_NATIVE_EVIDENCE_WRITTEN', 'case': name,
               'blender_version': bpy.app.version_string, 'registry': registry,
               'source_frames': case['source_frames'], 'samples': [], 'room': room,
               'semantics': measure.SEMANTICS, 'input_sha256': bound,
               'new_rgb_images_in_measurement_pass': 0, 'simulation_steps': 0,
               'animation_rebuilt': False, 'native_scene_saved': False,
               'measurement_added_camera_objects': 0, 'learned_inference': False,
               'camera_pose_source': 'actual per-observation native calibration; no moving camera object is recreated',
               'material_binding': 'opaque profile from the same hash-bound scene, matching original fixed snapshots and moving-capture material fingerprints'}
    material_plan = None
    total_joints = total_surfaces = 0
    started = time.monotonic()
    for index, f in enumerate(case['source_frames'], 1):
        frame, original = frames[f], source['frames'][f - 1]
        print(f'STEP68_EXTRACT_NATIVE_SAMPLE case={name} {index}/6 frame={f} people=1', flush=True)
        audit = capture.audit_sample(bpy, bundle, original, actors, rig, capsules)
        before = modules['lighting_study'].nonlighting_snapshot(bpy, scene, size)
        material = native.opaque_materials(scene)
        check_capture_geometry(frame, before, material, case)
        lighting = modules['stage_scene'].verify_lighting(bpy, scene, source['stage']['lighting'])
        evidence = native.collect_native(bpy, scene, size, registry)
        require(g.snapshot_from_evidence(evidence) == before, 'Copied mesh does not reproduce original native snapshot')
        if material_plan is None:
            material_plan = measure.surface_plan(evidence, registry)
            require(len(material_plan['samples']) == expected_counts['persistent_material_samples']
                    and {s['owner_id'] for s in material_plan['samples'].values()} == set(case['actor_ids']),
                    'Persistent single-actor material sample inventory changed')
            publish(root / work / 'surface_plan.json', material_plan)
        geometry = g.world_geometry(evidence, registry)
        domains = {view['camera_id']: modules['dm62_domain'].measure_domain(geometry, view['camera']) for view in frame['views']}
        check_camera_domains(domains, case)
        mesh_relative = f'{work}/meshes_{f:06d}.json.gz'
        modules['dm59_common'].save_mesh(safe(root, mesh_relative, exists=False), evidence)
        record = measure.measure_frame(frame, frame['views'], evidence, material_plan, modules, progress=True)
        joint_counts, surface_counts = record_counts(frame, record, material_plan, measure.STATES)
        total_joints += sum(joint_counts.values())
        total_surfaces += sum(surface_counts.values())
        evidence_relative = f'{work}/evidence_{f:06d}.json'
        publish(root / evidence_relative, record)
        after = modules['lighting_study'].nonlighting_snapshot(bpy, scene, size)
        require(after == before and native.opaque_materials(scene) == material,
                'Measurement changed the original scene or materials')
        require(modules['stage_scene'].verify_lighting(bpy, scene, source['stage']['lighting']) == lighting
                and capture.observe_render_settings(scene) == settings,
                'Measurement changed source lighting or image interpretation')
        summary['samples'].append({'source_frame': f, 'time_seconds': original['time_seconds'],
            'world_sample_id': frame['world_id'], 'mesh_file': mesh_relative,
            'mesh_sha256': sha(root / mesh_relative), 'evidence_file': evidence_relative,
            'evidence_sha256': sha(root / evidence_relative), 'snapshot_before': before,
            'snapshot_after': after, 'geometry_audit': audit, 'opaque_materials': material,
            'lighting_audit': lighting, 'camera_domains': domains})
        print(f'STEP68_NATIVE_SAMPLE_WRITTEN case={name} {index}/6 frame={f} views=5', flush=True)
    require(total_joints == expected_counts['joint_queries'] and total_surfaces == expected_counts['surface_queries'],
            'Native measurement query totals differ')
    recheck(root, bound)
    recheck(root, cp['files'])
    package_check(HERE)
    check_imported_sources(root)
    summary['elapsed_seconds'] = time.monotonic() - started
    summary['surface_plan_sha256'] = sha(root / work / 'surface_plan.json')
    summary['native_controls_sha256'] = sha(root / work / 'native_controls.json')
    publish(root / work / 'measurements.json', summary)
    print('NEW_MOTION_NATIVE_EVIDENCE_WRITTEN case=' + name, flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True)
    parser.add_argument('--case', choices=CASE_NAMES, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])
    root = Path(args.project).expanduser().resolve()
    try:
        run(root, args.case)
    except (Exception, KeyboardInterrupt) as error:
        failure = safe(root, WORK + '/' + args.case + '/native_failure.json', exists=False)
        if failure.parent.is_dir() and not failure.exists():
            publish(failure, {'status': 'STEP68_NATIVE_FAILED', 'case': args.case,
                              'error': str(error), 'traceback': traceback.format_exc()})
        print('STEP68_NATIVE_FAILED case=' + args.case + ': ' + str(error), flush=True)
        raise
