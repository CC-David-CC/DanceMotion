"""Native authoring witness for Step72 moving-camera request wiring.

Run after the separate fixed-camera probe has its original Step40 verification
report. This calls the accepted native helpers on the real saved scene, without
calling a renderer, creating annotations, saving a blend, or stepping physics.
It is release evidence, not a replacement capture or a successful RGB result.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys


def main(args):
    root = Path(args.bundle).resolve()
    code = Path(args.code).resolve()
    project = root / 'project'
    output = Path(args.output).resolve()
    sys.path.insert(0, str(code))
    import dm72_capture as orchestration
    from dm72_io import ordinary, publish, read, require, sha
    require(not output.exists(), 'Probe evidence already exists; preserve it')
    modules = orchestration.bind_modules(project)
    core = modules.core
    # The preserved authoring fixed render predates the owned process receipt.
    # Its complete original verification has now run in a fresh native process.
    # We exercise declaration + native geometry here, not the production
    # consumer that also requires an owned producer-process receipt.
    baseline = 'data/capture_step72_probe_fixed/annotations.json'
    fixed = read(project, baseline)
    fixed_report = read(project, 'data/capture_step72_probe_fixed/report.json')
    native_path = 'results/capture/probe_fixed_native_receipt.json'
    process_path = 'results/capture/probe_fixed_verify.receipt.json'
    fixed_native = read(root, native_path)
    verified_process = orchestration._process_receipt(root, process_path)
    require(fixed_native['status'] == 'STEP72_NATIVE_CAPTURE_VERIFICATION_COMPLETE'
            and fixed_native['verification'] == fixed_report
            and fixed_native['runtime']['pid'] == verified_process['pid']
            and fixed_native['annotations_sha256'] == sha(ordinary(project, baseline))
            and fixed_native['report_sha256'] == sha(ordinary(project, 'data/capture_step72_probe_fixed/report.json')),
            'Native fixed baseline proof changed')
    p = orchestration.paths('synchronous', 'moving', output_name='capture_step72_probe_moving_geometry',
                            work_name='probe_moving_geometry')
    clip = read(project, p['source'])
    schedule = modules.schedule.validate_request({
        'schema': modules.schedule.WORK_REQUEST_SCHEMA,
        'source_manifest': p['source'], 'source_sha256': sha(ordinary(project, p['source'])),
        'source_fps': 100, 'source_frames': [251], 'presentation_fps': None,
        'camera_order': [orchestration.MOVING],
    })
    publish(project / p['schedule'], schedule)
    publish(project / p['camera_request'], orchestration.camera_request_value(project, p, clip, fixed, baseline, modules))
    bundle = core.bind_inputs(project, p['inspection'], schedule_file=p['schedule'],
                              camera_request_file=p['camera_request'])
    prepared = {'case': 'synchronous', 'partition': 'moving', 'paths': p, 'source_frames': [251],
                'input_sha256': bundle['input_sha256'], 'scope': 'authoring geometry witness only'}
    import bpy
    import capture as native_capture
    from capture_cameras import prepare_native as prepare_camera_native, sample_native, original_snapshot
    from capture_lighting import material_snapshot
    from inspection_scene import read_saved_inspection_metadata, rebind_actors, signature
    from kinematics import make_dancer
    from surface_geometry import body_capsules
    from stage_scene import verify_stage_loaded, verify_lighting

    require(Path(native_capture.__file__).resolve() == ordinary(project, 'tools/capture_step40/capture.py').resolve(),
            'Wrong inherited native capture module')
    require(bpy.app.version_string == bundle['report']['blender_version'] == '5.0.1', 'Native version changed')
    require(str(Path(bpy.app.binary_path).resolve()) == fixed_native['runtime']['blender_binary_path']
            and sha(Path(bpy.app.binary_path)) == fixed_native['runtime']['blender_binary_sha256'],
            'Geometry probe must use the same native verification binary')
    blend = ordinary(project, bundle['blend_relative'])
    blend_before = sha(blend)
    print('STEP72_PROBE_LOAD_SAVED_ANIMATION_NO_RENDER', flush=True)
    bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    fixed = read_saved_inspection_metadata(scene, bundle['plan'], bundle['source_relative'],
                                           bundle['report']['source_sha256'], True)
    require(fixed == bundle['report']['fixed_cameras'], 'Saved native fixed-camera signatures changed')
    require(set(obj.name for obj in scene.objects if obj.type == 'CAMERA')
            == set(core.CAMERAS) | {'inspection_camera'}, 'Unexpected initial native camera inventory')
    size = bundle['clip']['stage']['capture_rig']['resolution']
    settings = native_capture.configure_render(scene, size)
    room = verify_stage_loaded(bpy, {**bundle['clip'], 'frames': bundle['selected']})
    camera_audit = prepare_camera_native(bpy, bundle, size)
    require(native_capture.observe_render_settings(scene) == settings, 'Camera declaration changed render settings')
    rig = make_dancer()
    capsules = body_capsules(rig)
    actors = rebind_actors(bpy, bundle['plan']['ids'], capsules)
    witnesses, maximum = [], 0.
    for source in bundle['selected']:
        geometry = native_capture.audit_sample(bpy, bundle, source, actors, rig, capsules)
        calibrations = sample_native(bpy, bundle, source, size)
        truth = core.frame_truth(source, bundle['clip']['fps'])
        require(set(calibrations) == {'camera_sweep_001'}, 'Wrong moving-camera sample inventory')
        camera = scene.objects['camera_sweep_001']
        scene.camera = camera
        bpy.context.view_layer.update()
        calibration = calibrations[camera.name]
        require(signature(camera, size) == calibration['native_signature'], 'Native sampled calibration changed')
        before = original_snapshot(bpy, scene, size, bundle)
        materials_before = material_snapshot(scene)
        light_before = verify_lighting(bpy, scene, bundle['clip']['stage']['lighting'])
        native = native_capture.native_pixels(bpy, scene, camera, truth, calibration)
        projected = core.expected_image_people(truth, calibration)
        errors = []
        for person in projected:
            for joint, value in person['joints'].items():
                error = math.dist(value['pixel_xy'], native[person['id']][joint])
                require(error <= core.PROJECTION_TOLERANCE_PX, 'Native moving-camera projection mismatch')
                errors.append(error)
        maximum = max(maximum, *errors)
        require(original_snapshot(bpy, scene, size, bundle) == before
                and material_snapshot(scene) == materials_before
                and verify_lighting(bpy, scene, bundle['clip']['stage']['lighting']) == light_before,
                'Projection probe changed original objects, materials or lighting')
        require(native_capture.observe_render_settings(scene) == settings, 'Probe changed capture settings')
        witnesses.append({
            'source_frame': source['frame'], 'time_seconds': source['time_seconds'], 'camera_id': camera.name,
            'geometry': geometry, 'calibration': calibration,
            'native_projected_joint_pixels': native, 'geometric_projected_people': projected,
            'maximum_projection_discrepancy_px': max(errors),
            'original_scene_snapshot_before_and_after': before,
            'materials_before_and_after': materials_before,
            'lighting_before_and_after': light_before,
        })
    core.recheck_inputs(project, bundle['input_sha256'])
    require(sha(blend) == blend_before == bundle['report']['blend_sha256'], 'Saved native scene bytes changed')
    baseline_report = 'data/capture_step72_probe_fixed/report.json'
    inputs = dict(bundle['input_sha256'])
    inputs[baseline_report] = sha(ordinary(project, baseline_report))
    report = {
        'schema': 'dancemotion.step72.moving_geometry_probe.v1',
        'status': 'STEP72_MOVING_CAMERA_GEOMETRY_PROBE_VERIFIED',
        'scope': 'Actual Blender geometry/calibration/projection witness only; moving RGB capture remains pending',
        'blender_version': bpy.app.version_string, 'prepared_request': prepared,
        'project_inputs_sha256': inputs,
        'release_helper_sha256': {name: sha(ordinary(code, name)) for name in ('dm72_capture.py', 'dm72_io.py')},
        'probe_script_sha256': sha(Path(__file__)),
        'native_capture_implementation_sha256': sha(ordinary(project, 'tools/capture_step40/capture.py')),
        'fixed_native_verification_receipt': {'path': native_path, 'sha256': sha(ordinary(root, native_path))},
        'fixed_verification_process_receipt': {'path': process_path, 'sha256': sha(ordinary(root, process_path))},
        'fixed_verification_log': {'path': verified_process['log'], 'sha256': verified_process['log_sha256']},
        'original_fixed_producer_process_receipt_available': False,
        'production_capture_consumer_exercised': False,
        'authoring_launch_scope': 'Original four fixed PNGs were rendered by the authoring exec harness; no past owned producer receipt is synthesized.',
        'render_settings': settings, 'room_native_audit': room,
        'camera_addition_native_audit': camera_audit, 'witnesses': witnesses,
        'joint_projection_checks': 32, 'maximum_native_projection_discrepancy_px': maximum,
        'projection_tolerance_px': core.PROJECTION_TOLERANCE_PX,
        'saved_blend_sha256_before': blend_before, 'saved_blend_sha256_after': sha(blend),
        'saved_blend_unchanged': True, 'original_scene_objects_materials_lighting_unchanged': True,
        'rendered_images': 0, 'annotations_created': False, 'native_scene_saved': False,
        'animation_rebuilt': False, 'simulation_steps': 0, 'learner_executed': False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    publish(output, report)
    print(report['status'], flush=True)
    print('Native projection discrepancy: ' + repr(maximum) + ' px', flush=True)
    print('Moving RGB images rendered: 0; full GPU capture remains pending.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', required=True, help='Isolated real-scene fixed-probe clone')
    parser.add_argument('--code', required=True, help='Release bundle containing dm72_capture.py')
    parser.add_argument('--output', required=True)
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    main(parser.parse_args(argv))
