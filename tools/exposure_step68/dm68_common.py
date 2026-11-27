"""Bind existing new-motion captures to one bounded surface-measurement study."""
from __future__ import annotations

import copy
import importlib
from pathlib import Path
import sys

from dm68_io import *

HERE = Path(__file__).resolve().parent
PACKAGE = 'tools/exposure_step68'
WORK = 'data/exposure_step68'
VIEW = 'renders/exposure_step68'
RETURN = 'data/exposure_step68_return.zip'
FAILURE_RETURN = 'data/exposure_step68_failure_return.zip'
CASE_NAMES = ('synchronous', 'cross_phase')
FIXED = ('room_NE', 'room_NW', 'room_SW', 'room_SE')
MOVING = 'camera_sweep_001'
STATUS = 'NEW_MOTION_SURFACE_EXPOSURE_VERIFIED'


def checkpoint():
    value = read(HERE, 'checkpoint.json')
    require(value['schema'] == 'dancemotion.step68.checkpoint.v1', 'Wrong Step68 checkpoint')
    return value


def design():
    value = read(HERE, 'design.json')
    require(value['schema'] == 'dancemotion.step68.surface_exposure_design.v1'
            and [case['name'] for case in value['cases']] == list(CASE_NAMES), 'Wrong frozen Step68 design')
    return value


def case_spec(root, name):
    require(name in CASE_NAMES, 'Unknown Step68 source performance')
    value = copy.deepcopy(next(case for case in design()['cases'] if case['name'] == name))
    plan_file = safe(root, WORK + '/plan.json', exists=False)
    if plan_file.exists():
        plan = read(root, WORK + '/plan.json')
        require(plan['schema'] == 'dancemotion.step68.surface_exposure_plan.v1'
                and plan['design_sha256'] == sha(HERE / 'design.json')
                and plan['checkpoint_sha256'] == checkpoint()['files'], 'Frozen Step68 plan changed')
        require(next(case for case in plan['cases'] if case['name'] == name) == value,
                'Case differs from the frozen Step68 plan')
    return value


def guard_outputs(root):
    for relative in (WORK, VIEW, RETURN, FAILURE_RETURN):
        require(not safe(root, relative, exists=False).exists(),
                'Step68 output exists; preserve it and return its evidence: ' + relative)


def check_imported_sources(root):
    expected = checkpoint()['files']
    result = {}
    root = Path(root).resolve()
    for module in tuple(sys.modules.values()):
        filename = getattr(module, '__file__', None)
        if not filename:
            continue
        path = Path(filename).resolve()
        if path.suffix != '.py' or not path.is_relative_to(root):
            continue
        relative = path.relative_to(root).as_posix()
        if relative.startswith(PACKAGE + '/') or '.venv' in path.parts:
            continue
        require(relative in expected and sha(safe(root, relative)) == expected[relative],
                'Imported source is undeclared or changed: ' + relative)
        result[relative] = expected[relative]
    return result


def bind_modules(root):
    cp = checkpoint()
    recheck(root, {path: h for path, h in cp['files'].items() if path.startswith(('src/', 'tools/'))})
    folders = sorted({str((root / path).parent) for path in cp['modules'].values()})
    for folder in reversed(folders):
        if folder not in sys.path:
            sys.path.insert(0, folder)
    modules = {}
    for name, relative in cp['modules'].items():
        old = sys.modules.get(name)
        require(old is None or Path(old.__file__).resolve() == safe(root, relative),
                'Foreign inherited project module: ' + name)
        modules[name] = importlib.import_module(name)
        require(Path(modules[name].__file__).resolve() == safe(root, relative), 'Wrong source module: ' + name)
    modules['capture_core'].check_dependencies(root)
    check_imported_sources(root)
    return modules


def build_plan(root, modules):
    """Pure binding of genuine returned metadata; native file checks are separate."""
    cp = checkpoint()
    recheck(root, cp['files'])
    prior = read(root, 'data/motion_step67/report.json')
    require(prior['status'] == 'NEW_MOTION_FIVE_CAMERA_ATLAS_VERIFIED'
            and prior['images'] == 60 and prior['joint_projection_checks'] == 1920
            and prior['unique_timestamped_joint_targets'] == 384 and prior['simulation_steps'] == 0,
            'Need the complete Step67 capture evidence')
    cases, episodes, world_ids = [], set(), set()
    for name in CASE_NAMES:
        case = case_spec(root, name)
        require(case['camera_order'] == [*FIXED, MOVING] and case['actor_ids'] == ['dancer_001']
                and len(case['source_frames']) == 6 and case['source_frames'] == sorted(set(case['source_frames'])),
                'Step68 source/camera/time scope changed')
        source = read(root, case['source'])
        receipt = modules['recorded_motion'].validate_recorded_clip(source, root)
        require(len(source['frames']) == receipt['samples'] == 1401
                and receipt['person_count'] == 1 and source['fps'] == 100, 'Original source inventory changed')
        native = read(root, case['inspection'])
        require(native['status'] == 'INSPECTION_SCENE_VERIFIED' and native['recorded_motion'] == receipt
                and native['source_manifest'] == case['source']
                and native['source_sha256'] == sha(safe(root, case['source']))
                and native['blend_file'] == case['blend']
                and native['blend_sha256'] == cp['native_files'][case['blend']], 'Native source receipt differs')
        captures = [{'annotation_path': case[part + '_annotation'],
                     'annotations': read(root, case[part + '_annotation'])} for part in ('fixed', 'moving')]
        rows = modules['dm65_catalog'].identity_rows(source, captures, modules)
        require(rows['lineage_tokens'] == case['lineage_tokens']
                and rows['camera_ids'] == sorted(case['camera_order'])
                and [row['truth']['source_frame'] for row in rows['frames']] == case['source_frames'],
                'Recorded source ancestry or observation identity changed')
        require(rows['episode_id'] not in episodes, 'Two physical performances were merged into one episode')
        episodes.add(rows['episode_id'])
        for row in rows['frames']:
            require(row['world_id'] not in world_ids and len(row['views']) == 5,
                    'Separate performances became one co-observation group')
            world_ids.add(row['world_id'])
        require([row['truth']['time_seconds'] for row in rows['frames']] == case['timestamps_seconds'],
                'Original source timestamps changed')
        for capture in captures:
            ann = capture['annotations']
            require(ann['source_manifest'] == case['source'] and ann['inspection_report'] == case['inspection']
                    and ann['blend_file'] == case['blend']
                    and ann['input_sha256'][case['blend']] == cp['native_files'][case['blend']],
                    'Image capture is detached from its original native scene')
            for image in ann['images']:
                require(sha(safe(root, image['path'])) == image['file']['sha256'], 'Original PNG changed')
        require(case['counts'] == {'world_timestamps': 6, 'people': 1, 'images_reused': 30,
                    'timestamped_joint_targets': 192, 'joint_queries': 960, 'surface_queries': 12420,
                    'persistent_material_samples': 414, 'native_mesh_snapshots': 6,
                    'camera_subset_checks': 192}, 'Frozen per-case workload differs')
        cases.append(case)
    require(len(episodes) == 2 and len(world_ids) == 12, 'Distinct source performance inventory changed')
    return {
        'schema': 'dancemotion.step68.surface_exposure_plan.v1', 'cases': cases,
        'design_sha256': sha(HERE / 'design.json'), 'checkpoint_sha256': cp['files'],
        'native_files': cp['native_files'], 'source_episodes': 2, 'related_source_groups': 1,
        'images_reused': 60, 'new_images': 0, 'simulation_steps': 0, 'animation_rebuilt': False,
        'joint_queries': 1920, 'surface_queries': 24840, 'native_mesh_snapshots': 12,
        'camera_subset_checks': 384, 'split_assignment': 'unassigned', 'training_approved': False,
        'step67_visual_review': 'pending_user_observations',
        'measurement_semantics': modules['dm59_measure'].SEMANTICS,
        'scope': 'Reuse each actual Step67 native scene and original five-camera PNGs. Separate material plans and Catalogs preserve scene-local addresses. Recompute primitive material-point and joint first-surface queries; no learned perception or visible-body-area claim.',
    }


def verify_capture_state(root, case, modules):
    """Run the unchanged verifier with actual, hash-bound native files present."""
    require(case == case_spec(root, case['name']), 'Unknown native measurement case')
    core = modules['capture_core']
    source = read(root, case['source'])
    captures, reports, bundles = [], [], []
    for part, cameras in (('fixed', list(FIXED)), ('moving', [MOVING])):
        bundle = core.bind_inputs(root, case['inspection'], schedule_file=case[part + '_schedule'],
                                 camera_request_file=case['camera_request'] if part == 'moving' else None)
        path = case[part + '_annotation']
        ann = read(root, path)
        checked = core.verify_annotations(root, ann, bundle)
        saved = read(root, case[part + '_report'])
        require(all(saved.get(key) == value for key, value in checked.items())
                and saved['annotations_sha256'] == sha(safe(root, path)), 'Existing capture verification differs')
        require(ann['selected_source_frames'] == case['source_frames'] and ann['camera_order'] == cameras
                and checked['people'] == 1 and checked['images'] == 6 * len(cameras)
                and checked['image_joint_projection_checks'] == 6 * len(cameras) * 32,
                'Original capture inventory changed')
        require(ann['source_manifest'] == case['source'] and ann['inspection_report'] == case['inspection']
                and ann['blend_file'] == case['blend'] and ann['capture_schedule']['presentation_fps'] is None
                and ann['simulation_steps_performed'] == 0 and ann['animation_rebuilt'] is False
                and ann['native_scene_saved'] is False, 'Original capture scope changed')
        if part == 'moving':
            request = ann['camera_request']
            require(request['framing_requirements'] == {MOVING: .03}
                    and request['baseline_annotations'] == case['fixed_annotation']
                    and request['baseline_annotations_sha256'] == sha(safe(root, case['fixed_annotation'])),
                    'Original full-body moving-camera request changed')
        page = core.preview_html(ann)
        require(safe(root, ann['preview']['path']).read_bytes() == page
                and ann['preview']['sha256'] == digest(page), 'Original image preview mapping changed')
        captures.append({'annotation_path': path, 'annotations': ann})
        reports.append(checked)
        bundles.append(bundle)
    fixed, moving = (item['annotations'] for item in captures)
    require(fixed['frames'] == moving['frames'] and fixed['render_settings'] == moving['render_settings']
            and fixed['recording_instances'] == moving['recording_instances'], 'Five-view world or appearance differs')
    rows = modules['dm65_catalog'].identity_rows(source, captures, modules)
    require(rows['lineage_tokens'] == case['lineage_tokens']
            and rows['camera_ids'] == sorted(case['camera_order'])
            and [row['truth']['source_frame'] for row in rows['frames']] == case['source_frames'],
            'Source ancestry or five-view identity changed')
    return source, captures, reports, bundles, rows


def measurement_input_bindings(root, case, captures):
    """Bind the actual images, native file, original receipts and frozen new plan."""
    result = {}
    def add(relative, expected):
        require(relative not in result or result[relative] == expected, 'Conflicting capture input hash')
        result[relative] = expected
    require([item['annotation_path'] for item in captures]
            == [case['fixed_annotation'], case['moving_annotation']], 'Wrong capture partition')
    for item in captures:
        ann = item['annotations']
        require(read(root, item['annotation_path']) == ann, 'Annotations changed in memory')
        for relative, h in ann['input_sha256'].items():
            add(relative, h)
        add(item['annotation_path'], sha(safe(root, item['annotation_path'])))
        for image in ann['images']:
            add(image['path'], image['file']['sha256'])
    for key in ('source', 'inspection', 'blend', 'fixed_schedule', 'moving_schedule',
                'camera_request', 'fixed_report', 'moving_report'):
        relative = case[key]
        add(relative, sha(safe(root, relative)))
    add(WORK + '/plan.json', sha(safe(root, WORK + '/plan.json')))
    require(result[case['blend']] == checkpoint()['native_files'][case['blend']], 'Native scene bytes changed')
    return result
