"""Copy the accepted ten-person native scene and measure five captured views.

No render, simulation, animation rebuild or added capture-camera object occurs
in this measurement pass. The moving camera uses its stored native calibration.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import traceback

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dm65_common import *
from dm65_catalog import identity_rows
from dm65_verify import (scope, verified_capture_state, measurement_input_bindings,
                         check_capture_geometry, check_camera_domains, record_counts)


def run(root):
    package_check(HERE)
    cp = checkpoint()
    recheck(root, cp['files'])
    modules = bind_modules(root)
    source = read(root, SOURCE)
    d = scope(source)
    plan = read(root, WORK + '/plan.json')
    require(plan['design'] == d and plan['design_sha256'] == sha(HERE / 'design.json')
            and plan['checkpoint_sha256'] == cp['files'] and plan['native_file'] == cp['native_file'],
            'Frozen Step65 plan changed')
    captures, _, bundles = verified_capture_state(root, modules)
    bundle = bundles[0]  # Existing saved scene; fixed work selection covers all five times.
    rows = identity_rows(source, captures, modules)
    frames = {row['truth']['source_frame']: row for row in rows['frames']}
    require(sorted(frames) == list(FRAMES), 'Native sample inventory changed')
    bound = measurement_input_bindings(root, captures)
    recheck(root, bound)
    core, g, native = (modules[name] for name in ('capture_core', 'dm54_geometry', 'dm54_native'))
    measure = modules['dm59_measure']
    import bpy
    require(bpy.app.version_string == '5.0.1', 'Use the accepted Blender 5.0.1')
    print('STEP65_NATIVE_CONTROLS', flush=True)
    controls = native.native_controls(bpy, core)
    modules['dm59_verify'].check_controls(controls)
    publish(root / WORK / 'native_controls.json', controls)
    print('STEP65_LOAD_ACCEPTED_TEN_PERSON_ANIMATION_NO_RENDER', flush=True)
    bpy.ops.wm.open_mainfile(filepath=str(safe(root, bundle['blend_relative'])), load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    inspect, capture = modules['inspection_scene'], modules['capture']
    settings = captures[0]['annotations']['render_settings']
    size = settings['resolution']
    fixed = inspect.read_saved_inspection_metadata(scene, bundle['plan'], bundle['source_relative'],
                                                    bundle['report']['source_sha256'], True)
    require(fixed == bundle['report']['fixed_cameras'], 'Native original camera inventory changed')
    require(capture.configure_render(scene, size) == settings, 'Render interpretation changed')
    rig = modules['kinematics'].make_dancer()
    capsules = modules['surface_geometry'].body_capsules(rig)
    actors = inspect.rebind_actors(bpy, d['actor_ids'], capsules)
    registry = g.registry_for(d['actor_ids'], capsules, source['stage'])
    room = modules['stage_scene'].verify_stage_loaded(bpy, {**source, 'frames': bundle['selected']})
    room = {key: value for key, value in room.items() if key != 'limitations'}
    summary = {'schema': 'dancemotion.step65.native_measurement.v1', 'status': 'TEN_PERSON_NATIVE_EVIDENCE_WRITTEN',
               'blender_version': bpy.app.version_string, 'registry': registry, 'source_frames': list(FRAMES),
               'samples': [], 'room': room, 'semantics': measure.SEMANTICS, 'input_sha256': bound,
               'new_rgb_images_in_measurement_pass': 0, 'simulation_steps': 0,
               'animation_rebuilt': False, 'native_scene_saved': False, 'measurement_added_camera_objects': 0,
               'learned_inference': False,
               'camera_pose_source': 'actual per-observation native calibration; no moving camera object is recreated',
               'material_binding': 'opaque profile from the same hash-bound source scene, matching moving-capture material fingerprints and original snapshots'}
    material_plan = None
    total_joints = total_surfaces = 0
    started = time.monotonic()
    for index, f in enumerate(FRAMES, 1):
        frame, original = frames[f], source['frames'][f - 1]
        print(f'STEP65_EXTRACT_NATIVE_SAMPLE {index}/{len(FRAMES)} frame={f} people=10', flush=True)
        audit = capture.audit_sample(bpy, bundle, original, actors, rig, capsules)
        before = modules['lighting_study'].nonlighting_snapshot(bpy, scene, size)
        material = native.opaque_materials(scene)
        check_capture_geometry(frame, before, material)
        lighting = modules['stage_scene'].verify_lighting(bpy, scene, source['stage']['lighting'])
        evidence = native.collect_native(bpy, scene, size, registry)
        require(g.snapshot_from_evidence(evidence) == before, 'Copied mesh does not reproduce native snapshot')
        if material_plan is None:
            material_plan = measure.surface_plan(evidence, registry)
            require(len(material_plan['samples']) == 4140, 'Persistent material sample inventory changed')
            require({pid: sum(sample['owner_id'] == pid for sample in material_plan['samples'].values())
                     for pid in d['actor_ids']} == {pid: 414 for pid in d['actor_ids']},
                    'A declared dancer lost persistent material samples')
            publish(root / WORK / 'surface_plan.json', material_plan)
        geometry = g.world_geometry(evidence, registry)
        domains = {view['camera_id']: modules['dm62_domain'].measure_domain(geometry, view['camera']) for view in frame['views']}
        check_camera_domains(domains, d)
        mesh_rel = f'{WORK}/meshes_{f:06d}.json.gz'
        modules['dm59_common'].save_mesh(safe(root, mesh_rel, exists=False), evidence)
        record = measure.measure_frame(frame, frame['views'], evidence, material_plan, modules, progress=True)
        joint_counts, surface_counts = record_counts(frame, record, material_plan, measure.STATES)
        total_joints += sum(joint_counts.values())
        total_surfaces += sum(surface_counts.values())
        evidence_rel = f'{WORK}/evidence_{f:06d}.json'
        publish(root / evidence_rel, record)
        after = modules['lighting_study'].nonlighting_snapshot(bpy, scene, size)
        require(after == before and native.opaque_materials(scene) == material,
                'Measurement changed original scene or materials')
        require(modules['stage_scene'].verify_lighting(bpy, scene, source['stage']['lighting']) == lighting
                and capture.observe_render_settings(scene) == settings,
                'Measurement changed source lighting or image interpretation')
        summary['samples'].append({'source_frame': f, 'time_seconds': original['time_seconds'],
            'world_sample_id': frame['world_id'], 'mesh_file': mesh_rel, 'mesh_sha256': sha(root / mesh_rel),
            'evidence_file': evidence_rel, 'evidence_sha256': sha(root / evidence_rel),
            'snapshot_before': before, 'snapshot_after': after, 'geometry_audit': audit,
            'opaque_materials': material, 'lighting_audit': lighting, 'camera_domains': domains})
        print(f'STEP65_NATIVE_SAMPLE_WRITTEN {index}/{len(FRAMES)} frame={f} views=5', flush=True)
    require(total_joints == 8000 and total_surfaces == 103500, 'Native measurement query totals differ')
    recheck(root, bound)
    recheck(root, cp['files'])
    package_check(HERE)
    check_imported_sources(root)
    summary['elapsed_seconds'] = time.monotonic() - started
    summary['surface_plan_sha256'] = sha(root / WORK / 'surface_plan.json')
    summary['native_controls_sha256'] = sha(root / WORK / 'native_controls.json')
    publish(root / WORK / 'measurements.json', summary)
    print('TEN_PERSON_NATIVE_EVIDENCE_WRITTEN', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', default='.')
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])
    root = Path(args.project).expanduser().resolve()
    try:
        run(root)
    except Exception as error:
        failure = safe(root, WORK + '/native_failure.json', exists=False)
        if failure.parent.is_dir() and not failure.exists():
            publish(failure, {'status': 'STEP65_NATIVE_FAILED', 'error': str(error), 'traceback': traceback.format_exc()})
        print('STEP65_NATIVE_FAILED: ' + str(error), flush=True)
        raise
