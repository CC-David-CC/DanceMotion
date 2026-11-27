"""Render the frozen Step72 frames through the unchanged Step40 capture path.

The four complete native scenes must already have their original inspection
readbacks. This module only writes new capture requests, images, annotations,
verification receipts and logs. It never creates a scene or steps simulation.
"""
from __future__ import annotations

import copy
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace

from dm72_io import ordinary, publish, read, require, sha


CASES = ('synchronous', 'cross_phase', 'left', 'right')
FIXED = ('room_NE', 'room_NW', 'room_SW', 'room_SE')
MOVING = 'camera_sweep_001'
PARTITIONS = ('fixed', 'moving')
WORK = 'data/step72_work'


def bind_modules(project):
    project = Path(project).resolve()
    expected = {
        'capture_core': 'tools/capture_step40/capture_core.py',
        'capture_schedule': 'tools/capture_step40/capture_schedule.py',
        'capture_cameras': 'tools/capture_step40/capture_cameras.py',
        'recorded_motion': 'src/recorded_motion.py',
        'inspection_scene': 'src/inspection_scene.py',
        'kinematics': 'src/kinematics.py',
    }
    for name, relative in expected.items():
        if name in sys.modules:
            require(Path(sys.modules[name].__file__).resolve() == ordinary(project, relative).resolve(),
                    'Foreign project module already loaded: ' + name)
    for folder in ('src', 'tools/capture_step40'):
        directory = str(project / folder)
        if directory not in sys.path:
            sys.path.insert(0, directory)
    result = {name: importlib.import_module(name) for name in expected}
    for name, module in result.items():
        require(Path(module.__file__).resolve() == ordinary(project, expected[name]).resolve(),
                'Wrong capture runtime module: ' + name)
    result['capture_core'].check_dependencies(project)
    return SimpleNamespace(core=result['capture_core'], schedule=result['capture_schedule'],
                           cameras=result['capture_cameras'], recorded=result['recorded_motion'])


def paths(case, partition, *, output_name=None, work_name=None):
    require(case in CASES and partition in PARTITIONS, 'Unknown capture case/partition')
    default = 'capture_step72_' + case + '_' + partition
    output_name = default if output_name is None else output_name
    work_name = case + '_' + partition if work_name is None else work_name
    for name in (output_name, work_name):
        require(isinstance(name, str) and name and all(c.isascii() and (c.isalnum() or c in '_-.') for c in name)
                and name not in ('.', '..'), 'Unsafe capture output/request name')
    require(output_name.startswith('capture_step72_'), 'Capture outputs must remain in the Step72 namespace')
    return {
        'source': 'data/physics_step72_' + case + '.json',
        'inspection': 'data/physics_step72_' + case + '_inspection_report.json',
        'blend': 'scenes/physics_step72_' + case + '_inspection.blend',
        'output_name': output_name,
        'schedule': WORK + '/' + work_name + '_work.json',
        'camera_request': WORK + '/' + work_name + '_camera_request.json',
        'annotations': 'data/' + output_name + '/annotations.json',
        'report': 'data/' + output_name + '/report.json',
        'native_receipt': 'results/capture/' + work_name + '_native_receipt.json',
        'render_process_receipt': 'results/capture/' + work_name + '.receipt.json',
        'verification_process_receipt': 'results/capture/' + work_name + '_verify.receipt.json',
    }


def _native_case(root, case, modules):
    root = Path(root).resolve()
    project = root / 'project'
    selection = read(root, 'selection.json')
    require(selection['schema'] == 'dancemotion.step72.coverage_selection.v1'
            and set(selection['cases']) == set(CASES), 'Unexpected frozen case inventory')
    chosen = selection['cases'][case]
    p = paths(case, 'fixed')
    clip = read(project, p['source'])
    receipt = modules.recorded.validate_recorded_clip(clip, project)
    report = read(project, p['inspection'])
    require(clip['fps'] == 100 and len(clip['frames']) == 1401
            and receipt['person_count'] == 1, 'Full singleton source recording required')
    require(report['status'] == 'INSPECTION_SCENE_VERIFIED'
            and report['verified_after_native_file_reopen'] is True
            and report['blender_version'] == '5.0.1'
            and report['source_samples'] == 1401 and report['person_states_checked'] == 1401,
            'Full Blender 5.0.1 native readback is missing')
    require(report['source_manifest'] == p['source'] and report['source_sha256'] == sha(ordinary(project, p['source']))
            and report['blend_file'] == p['blend'] and report['blend_sha256'] == sha(ordinary(project, p['blend'])),
            'Native source or blend bytes changed')
    require(report['fixed_camera_count'] == 4 and set(report['fixed_cameras']) == set(FIXED),
            'Fixed camera inventory changed')
    modules.core.check_geometry_audit(report['geometry_audit'], 1401)
    motion = clip['motion']
    require(len(motion['instances']) == 1, 'Expected one recorded instance')
    instance = motion['instances'][0]
    require(instance['id'] == 'dancer_001' and instance['translation_xy_m'] == [0., 0.],
            'Singleton placement/identity changed')
    source = motion['recordings'][instance['recording_id']]
    require(source['canonical_sha256'] == chosen['canonical_sha256']
            and source['canonical_file'] == chosen['canonical_file']
            and source['trial'] == chosen['trial']
            and source['source_report'] == chosen['source_report']
            and source['source_report_sha256'] == chosen['source_report_sha256'],
            'Native scene is detached from the selected physical recording')
    tokens = modules.recorded.source_lineage_tokens(motion['recordings'])
    require('experiment:70eb372f6cd85dd814775eee3bdd7b6f92827b76006a122414aeb5c38c155bd9' in tokens,
            'Accepted source-family ancestor was lost')
    for frame, timestamp in zip(chosen['source_frames'], chosen['selected_timestamps_seconds']):
        require(clip['frames'][frame - 1]['frame'] == frame
                and clip['frames'][frame - 1]['time_seconds'] == timestamp,
                'Original selected timestamp changed')
    return selection, clip, report, tokens


def moving_definition(clip, fixed_annotations):
    """Same Step67 camera path, with optics from this run's actual fixed camera."""
    optics = copy.deepcopy(fixed_annotations['cameras']['room_NE']['native_signature'])
    optics.pop('matrix_world')
    return {
        'id': MOVING, 'optics': optics,
        'trajectory': {
            'schema': 'dancemotion.fixed_target_quintic_translation.v1',
            'target_m': [0., 0., 1.],
            'knots': [
                {'time_seconds': clip['frames'][0]['time_seconds'], 'location_m': [-2., -4.5, 1.3]},
                {'time_seconds': clip['frames'][-1]['time_seconds'], 'location_m': [2., -4.5, 1.3]},
            ],
        },
    }


def camera_request_value(project, p, clip, fixed_annotations, baseline, modules):
    """One structural moving-camera declaration shared with native authoring probes."""
    return {
        'schema': modules.cameras.DOMAIN_SCHEMA,
        'source_manifest': p['source'], 'source_sha256': sha(ordinary(project, p['source'])),
        'inspection_report': p['inspection'], 'inspection_report_sha256': sha(ordinary(project, p['inspection'])),
        'baseline_annotations': baseline, 'baseline_annotations_sha256': sha(ordinary(project, baseline)),
        'camera_order': [MOVING], 'added_cameras': [moving_definition(clip, fixed_annotations)],
        'framing_requirements': {MOVING: .03},
    }


def prepare_capture(root, case, partition, *, frames=None, output_name=None,
                    work_name=None, baseline_name=None):
    """Create requests and bind inputs for one capture.

Explicit smaller frame lists are only for isolated authoring probes: they must
use distinct output/request names. The production capture() always uses the
entire frozen selection, with no frame-budget CLI or alternative renderer.
"""
    root = Path(root).resolve()
    project = root / 'project'
    modules = bind_modules(project)
    selection, clip, native, tokens = _native_case(root, case, modules)
    frozen_frames = selection['cases'][case]['source_frames']
    selected = list(frozen_frames if frames is None else frames)
    modules.schedule.validate_selection(selected)
    require(set(selected) <= set(range(1, 1402)), 'Probe frame is outside the accepted recording')
    if frames is not None:
        require(output_name is not None and work_name is not None
                and output_name != 'capture_step72_' + case + '_' + partition
                and work_name != case + '_' + partition,
                'Explicit probe frames require distinct capture and request names')
    p = paths(case, partition, output_name=output_name, work_name=work_name)
    require(not (project / ('data/' + p['output_name'])).exists()
            and not (project / ('renders/' + p['output_name'])).exists(),
            'Capture output already exists; preserve it')
    (project / WORK).mkdir(parents=True, exist_ok=True)
    cameras = list(FIXED) if partition == 'fixed' else [MOVING]
    schedule = modules.schedule.validate_request({
        'schema': modules.schedule.WORK_REQUEST_SCHEMA,
        'source_manifest': p['source'], 'source_sha256': sha(ordinary(project, p['source'])),
        'source_fps': 100, 'source_frames': selected, 'presentation_fps': None,
        'camera_order': cameras,
    })
    publish(project / p['schedule'], schedule)
    # Parent Python owns only structural declarations and immutable-byte binding.
    # Exact camera arithmetic is performed by capture and its native verifier.
    source_receipt = modules.recorded.validate_recorded_clip(clip, project)
    inputs = dict(source_receipt['input_sha256'])
    inputs.update(modules.core.check_dependencies(project))
    inputs.update({p['source']: sha(ordinary(project, p['source'])),
                   p['inspection']: sha(ordinary(project, p['inspection'])),
                   p['blend']: sha(ordinary(project, p['blend'])),
                   p['schedule']: sha(ordinary(project, p['schedule']))})
    if partition == 'moving':
        baseline_name = 'capture_step72_' + case + '_fixed' if baseline_name is None else baseline_name
        modules.core.output_name(baseline_name)
        baseline = 'data/' + baseline_name + '/annotations.json'
        fixed = read(project, baseline)
        baseline_schedule = fixed['schedule_file']
        require(Path(baseline_schedule).parent.as_posix() == WORK
                and baseline_schedule.endswith('_work.json'), 'Fixed baseline schedule is outside this run')
        baseline_work = Path(baseline_schedule).name.removesuffix('_work.json')
        baseline_prepared = {
            'case': case, 'partition': 'fixed',
            'paths': paths(case, 'fixed', output_name=baseline_name, work_name=baseline_work),
            'source_frames': fixed['selected_source_frames'], 'camera_order': list(FIXED),
            'expected_images': len(fixed['selected_source_frames']) * len(FIXED),
        }
        verify_capture(root, baseline_prepared)
        require(fixed['source_manifest'] == p['source'] and fixed['inspection_report'] == p['inspection']
                and set(selected) <= set(fixed['selected_source_frames']), 'Wrong fixed baseline for moving capture')
        camera = camera_request_value(project, p, clip, fixed, baseline, modules)
        publish(project / p['camera_request'], camera)
        inputs[p['camera_request']] = sha(ordinary(project, p['camera_request']))
        inputs[baseline] = sha(ordinary(project, baseline))
    return {
        'case': case, 'partition': partition, 'paths': p,
        'source_frames': selected, 'camera_order': cameras,
        'expected_images': len(selected) * len(cameras),
        'input_sha256': inputs, 'selection_sha256': sha(ordinary(root, 'selection.json')),
        'lineage_tokens': tokens, 'split_assignment': 'unassigned',
        'probe': frames is not None,
    }


def capture_command(root, blender, prepared):
    project = Path(root).resolve() / 'project'
    p = prepared['paths']
    command = [str(blender), '--factory-startup', '--disable-autoexec', '-b', '-t', '2',
               '--python-exit-code', '1', '--python', str(project / 'tools/capture_step40/capture.py'), '--',
               '--project', str(project), '--inspection-report', p['inspection'],
               '--schedule', p['schedule'], '--output-name', p['output_name']]
    if prepared['partition'] == 'moving':
        command += ['--camera-request', p['camera_request']]
    return command


def verify_command(root, blender, prepared):
    root = Path(root).resolve()
    binary = Path(blender).resolve()
    binary_sha = sha(binary)
    if 'blender_binary_sha256' in prepared:
        require(binary_sha == prepared['blender_binary_sha256']
                and str(binary) == prepared['blender_binary_path'], 'Capture Blender changed before verification')
    return [str(binary), '--factory-startup', '--disable-autoexec', '-b', '-t', '2',
            '--python-exit-code', '1', '--python', str(Path(__file__).resolve().parent / 'dm72_native_verify.py'), '--',
            '--bundle', str(root), '--case', prepared['case'], '--partition', prepared['partition'],
            '--output-name', prepared['paths']['output_name'], '--receipt', prepared['paths']['native_receipt'],
            '--expected-blender-path', str(binary), '--expected-blender-sha256', binary_sha]


def _process_receipt(root, relative):
    result = read(root, relative)
    require(result.get('schema') == 'dancemotion.step72.process.v1'
            and result.get('succeeded') is True and result.get('returncode') == 0
            and result.get('process_started') is True and result.get('child_exit_observed') is True
            and type(result.get('pid')) is int and result['pid'] > 0,
            'Successful owned process receipt required: ' + relative)
    log = ordinary(root, result['log'])
    require(sha(log) == result['log_sha256'] and log.stat().st_size == result['log_bytes'],
            'Process log differs from its receipt')
    return result


def _argument(command, name):
    require(isinstance(command, list) and command.count(name) == 1
            and command.index(name) + 1 < len(command), 'Missing/duplicate process argument: ' + name)
    return command[command.index(name) + 1]


def verify_capture(root, prepared):
    """Consume exact native verification and its two successful process receipts.

No calibration, projection, annotation header or preview is recomputed in the
outer Python. Original verification remains entirely in Blender's interpreter.
Executable paths are historical metadata; copied runs need no old host binary.
"""
    root = Path(root).resolve()
    project = root / 'project'
    modules = bind_modules(project)
    p = prepared['paths']
    if 'selection_sha256' in prepared:
        require(sha(ordinary(root, 'selection.json')) == prepared['selection_sha256'],
                'Frozen selection changed during capture')
    document = read(project, p['annotations'])
    stored = read(project, p['report'])
    native = read(root, p['native_receipt'])
    require(native.get('schema') == 'dancemotion.step72.native_verification.v1'
            and native.get('status') == 'STEP72_NATIVE_CAPTURE_VERIFICATION_COMPLETE'
            and native.get('original_verifier_returned') is True
            and native['case'] == prepared['case'] and native['partition'] == prepared['partition']
            and native['output_name'] == p['output_name'], 'Native verifier receipt is missing or belongs to another capture')
    require(native['verification'] == stored, 'Native receipt/report values differ')
    runtime = native['runtime']
    render_process = _process_receipt(root, p['render_process_receipt'])
    verify_process = _process_receipt(root, p['verification_process_receipt'])
    require(runtime['blender_version'] == '5.0.1'
            and verify_process['pid'] == runtime['pid'] and render_process['pid'] != runtime['pid'],
            'Capture and native verification must be distinct completed processes')
    render_command, verify_command_line = render_process['command'], verify_process['command']
    require(render_command[0] == verify_command_line[0] == runtime['blender_binary_path']
            == native['expected_capture_blender_path']
            and runtime['blender_binary_sha256'] == native['expected_capture_blender_sha256']
            == _argument(verify_command_line, '--expected-blender-sha256')
            and _argument(verify_command_line, '--expected-blender-path') == runtime['blender_binary_path'],
            'Capture/native verification Blender binding differs')
    old_render_root, old_verify_root = Path(render_process['cwd']), Path(verify_process['cwd'])
    require(_argument(render_command, '--python') == str(old_render_root / 'project/tools/capture_step40/capture.py')
            and _argument(render_command, '--project') == str(old_render_root / 'project')
            and _argument(render_command, '--inspection-report') == p['inspection']
            and _argument(render_command, '--schedule') == p['schedule']
            and _argument(render_command, '--output-name') == p['output_name']
            and _argument(verify_command_line, '--python') == str(old_verify_root / 'dm72_native_verify.py')
            and _argument(verify_command_line, '--bundle') == str(old_verify_root)
            and _argument(verify_command_line, '--case') == prepared['case']
            and _argument(verify_command_line, '--partition') == prepared['partition']
            and _argument(verify_command_line, '--output-name') == p['output_name']
            and _argument(verify_command_line, '--receipt') == p['native_receipt'],
            'Owned commands do not execute the declared original capture/native verifier')
    require(_argument(render_command, '--python-exit-code') == _argument(verify_command_line, '--python-exit-code') == '1',
            'Native Python failures must fail their child process')
    required_code = {'tools/capture_step40/capture.py', 'tools/capture_step40/verify.py',
                     'tools/capture_step40/capture_core.py', 'tools/capture_step40/capture_cameras.py',
                     'tools/capture_step40/capture_schedule.py'}
    require(required_code <= set(native['project_code_sha256'])
            and set(native['release_code_sha256']) == {'dm72_native_verify.py', 'dm72_io.py'},
            'Native proof omits original implementation bindings')
    for name, expected in native['project_code_sha256'].items():
        require(sha(ordinary(project, name)) == expected, 'Native project code changed: ' + name)
    for name, expected in native['release_code_sha256'].items():
        require(sha(ordinary(Path(__file__).resolve().parent, name)) == expected, 'Native wrapper code changed: ' + name)
    for field, actual_path in (('annotations', 'project/' + p['annotations']), ('report', 'project/' + p['report'])):
        require(native[field + '_path'] == actual_path
                and native[field + '_sha256'] == sha(ordinary(root, actual_path)), 'Native verified artifact changed: ' + field)
    require(native['project_input_sha256'] == document['input_sha256'], 'Native input snapshot differs from annotations')
    if 'input_sha256' in prepared:
        require(document['input_sha256'] == prepared['input_sha256'], 'Prepared capture input snapshot changed')
    modules.core.recheck_inputs(project, native['project_input_sha256'])
    _, clip, source_native, _ = _native_case(root, prepared['case'], modules)
    require(document['source_manifest'] == p['source'] and document['inspection_report'] == p['inspection']
            and document['blend_file'] == p['blend'] and document['source_sample_count'] == 1401
            and document['source_fps'] == 100 and document['schedule_file'] == p['schedule']
            and document['native_checks']['blender_version'] == source_native['blender_version'],
            'Native capture source/readback identity changed')
    expected_status = 'FIXED_CAMERA_SMOKE_VERIFIED' if prepared['partition'] == 'fixed' else 'SAMPLED_CAMERA_SMOKE_VERIFIED'
    checked = stored
    require(stored['status'] == expected_status and stored['annotations_sha256'] == native['annotations_sha256']
            and stored['complete_schedule_rendered'] is True and stored['inputs_unchanged'] is True
            and stored['projection_tolerance_px'] == .002 and stored['geometry_tolerance_m'] == 1e-6,
            'Original native verification gates are missing or changed')
    require(document['camera_order'] == prepared['camera_order']
            and checked['people'] == 1 and checked['images'] == prepared['expected_images']
            and checked['source_frames'] == prepared['source_frames']
            and checked['image_joint_projection_checks'] == prepared['expected_images'] * 32,
            'Capture lost a declared frame, view, actor or joint')
    require(document['simulation_steps_performed'] == 0 and document['animation_rebuilt'] is False
            and document['native_scene_saved'] is False, 'Capture changed the accepted animation')
    require(checked['capture_schedule']['presentation_fps'] is None, 'Sparse capture cannot claim uniform video timing')
    preview = document['preview']
    require(preview['path'] == 'renders/' + p['output_name'] + '/index.html'
            and native['preview_path'] == 'project/' + preview['path']
            and sha(ordinary(project, preview['path'])) == preview['sha256'] == native['preview_sha256'],
            'Native-verified preview bytes changed')
    require(native['source_frames'] == document['selected_source_frames'] == prepared['source_frames']
            and native['camera_order'] == prepared['camera_order']
            and native['rendered_images'] == native['simulation_steps'] == 0
            and native['native_scene_saved'] is False, 'Native verification scope changed')
    expected_keys = [(frame, camera) for frame in prepared['source_frames'] for camera in prepared['camera_order']]
    require([(image['source_frame'], image['camera_id']) for image in document['images']] == expected_keys,
            'Native image ordering/inventory changed')
    image_files = [{'path': 'project/' + image['path'], 'sha256': image['file']['sha256'],
                    'source_frame': image['source_frame'], 'camera_id': image['camera_id']} for image in document['images']]
    require(native['image_files'] == image_files, 'Native PNG bindings changed')
    for image in image_files:
        require(sha(ordinary(root, image['path'])) == image['sha256'], 'Native verified PNG changed')
    require([frame['source_frame'] for frame in document['frames']] == prepared['source_frames'],
            'Native world-frame inventory changed')
    for frame in document['frames']:
        original = clip['frames'][frame['source_frame'] - 1]
        require(frame['time_seconds'] == original['time_seconds'] and len(frame['people']) == 1
                and frame['people'][0]['canonical_state'] == original['people'][0]
                and len(frame['people'][0]['joints_world_m']) == 32, 'Native original state/clock changed')
    if prepared['partition'] == 'moving':
        require(_argument(render_command, '--camera-request') == p['camera_request']
                and document['camera_request_file'] == p['camera_request'], 'Moving-camera request binding changed')
    proof = {
        'case': prepared['case'], 'partition': prepared['partition'],
        'annotations_path': 'project/' + p['annotations'], 'annotations_sha256': sha(ordinary(project, p['annotations'])),
        'report_path': 'project/' + p['report'], 'report_sha256': sha(ordinary(project, p['report'])),
        'schedule_path': 'project/' + p['schedule'], 'schedule_sha256': sha(ordinary(project, p['schedule'])),
        'input_sha256': native['project_input_sha256'], 'verification': checked,
        'native_receipt_path': p['native_receipt'], 'native_receipt_sha256': sha(ordinary(root, p['native_receipt'])),
        'render_process_receipt_path': p['render_process_receipt'],
        'render_process_receipt_sha256': sha(ordinary(root, p['render_process_receipt'])),
        'verification_process_receipt_path': p['verification_process_receipt'],
        'verification_process_receipt_sha256': sha(ordinary(root, p['verification_process_receipt'])),
        'render_log_path': render_process['log'], 'render_log_sha256': render_process['log_sha256'],
        'verification_log_path': verify_process['log'], 'verification_log_sha256': verify_process['log_sha256'],
        'preview_path': native['preview_path'], 'preview_sha256': native['preview_sha256'],
        'native_runtime': runtime,
    }
    if prepared['partition'] == 'moving':
        proof.update(camera_request_path='project/' + p['camera_request'],
                     camera_request_sha256=sha(ordinary(project, p['camera_request'])))
    return document, stored, proof


def load_capture(root, case, partition):
    """Read a complete production capture without creating requests or outputs."""
    selection = read(root, 'selection.json')
    frames = selection['cases'][case]['source_frames']
    cameras = list(FIXED) if partition == 'fixed' else [MOVING]
    prepared = {'case': case, 'partition': partition, 'paths': paths(case, partition),
                'source_frames': frames, 'camera_order': cameras,
                'expected_images': len(frames) * len(cameras)}
    return verify_capture(root, prepared)


def capture(root, blender, execute):
    """Execute all eight full frozen captures; execute(bundle_root, argv, log_path)."""
    root = Path(root).resolve()
    project = root / 'project'
    require(callable(execute), 'Subprocess owner callback required')
    logs = root / 'results/capture'
    require(not logs.exists(), 'Capture run already exists; preserve its evidence')
    logs.mkdir(parents=True, exist_ok=False)
    commands, proofs, immutable = [], [], {}
    binary = Path(blender).resolve()
    binary_sha = sha(binary)
    common_stage = common_cameras = None
    for case in CASES:
        modules = bind_modules(project)
        _, clip, native, _ = _native_case(root, case, modules)
        if common_stage is None:
            common_stage, common_cameras = clip['stage'], native['fixed_cameras']
        require(clip['stage'] == common_stage and native['fixed_cameras'] == common_cameras,
                'Body scene stage, lighting or fixed cameras differ across cases')
        for partition in PARTITIONS:
            prepared = prepare_capture(root, case, partition)
            prepared['blender_binary_path'] = str(binary)
            prepared['blender_binary_sha256'] = binary_sha
            require(sha(binary) == binary_sha, 'Capture Blender binary changed')
            for name, digest in prepared['input_sha256'].items():
                require(name not in immutable or immutable[name] == digest, 'A shared capture input changed')
                immutable[name] = digest
            commands.append(execute(root, capture_command(root, binary, prepared), logs / (case + '_' + partition + '.log')))
            require(sha(binary) == binary_sha, 'Capture Blender binary changed during rendering')
            commands.append(execute(root, verify_command(root, binary, prepared), logs / (case + '_' + partition + '_verify.log')))
            _, _, proof = verify_capture(root, prepared)
            proofs.append(proof)
            print('STEP72_CAPTURE_VERIFIED case=' + case + ' partition=' + partition
                  + ' images=' + str(prepared['expected_images']), flush=True)
    bind_modules(project).core.recheck_inputs(project, immutable)
    require(len(proofs) == 8 and sum(p['verification']['images'] for p in proofs) == 480,
            'Incomplete frozen capture set')
    report = {'schema': 'dancemotion.step72.capture.v1', 'status': 'STEP72_FIVE_CAMERA_COVERAGE_CAPTURE_VERIFIED',
              'images': 480, 'captures': proofs, 'commands': commands,
              'selection_sha256': sha(ordinary(root, 'selection.json')),
              'preserved_project_inputs_sha256': immutable, 'simulation_steps': 0,
              'animation_rebuilt': False, 'native_scene_saved': False, 'learner_executed': False,
              'source_family_count': 1, 'split_assignment': 'unassigned'}
    report['capture_and_verification_blender_sha256'] = binary_sha
    publish(logs / 'report.json', report)
    return report
