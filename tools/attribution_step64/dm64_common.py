"""Step64 orchestration only; all physical and observation primitives are inherited."""
from __future__ import annotations

import copy
import importlib
from pathlib import Path
import sys

from dm64_io import *

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
WORK = 'data/attribution_step64'
VIEW = 'renders/attribution_step64'
RETURN = 'data/attribution_step64_return.zip'
FAILURE_RETURN = 'data/attribution_step64_failure_return.zip'
SOURCE = 'data/physics_step64.json'
IMPORT = 'data/physics_step64_import_report.json'
INSPECTION = 'data/physics_step64_inspection_report.json'
BLEND = 'scenes/physics_step64_inspection.blend'
CAPTURE = 'capture_step64_smoke'
ANNOTATION = 'data/' + CAPTURE + '/annotations.json'
REQUEST = WORK + '/instances.json'
SCHEDULE = WORK + '/capture_work.json'
STATUS = 'THREE_DANCER_ATTRIBUTION_SMOKE_VERIFIED'
CATALOG_PATHS = {'source': SOURCE, 'annotation': ANNOTATION,
                 'plan': WORK + '/surface_plan.json',
                 'measurements': WORK + '/measurements.json'}


def design():
    return read(HERE, 'design.json')


def checkpoint():
    return read(HERE, 'checkpoint.json')


def guard_outputs(root):
    for relative in (WORK, VIEW, RETURN, FAILURE_RETURN, SOURCE, IMPORT, INSPECTION,
                     BLEND, 'data/' + CAPTURE, 'renders/' + CAPTURE):
        require(not safe(root, relative, exists=False).exists(),
                'Step64 output already exists; preserve it: ' + relative
                + '. Return the existing completion/failure ZIP instead of rerunning.')


def bind_modules(root):
    root = Path(root).resolve()
    cp = checkpoint()
    for name, relative in cp['modules'].items():
        path = safe(root, relative)
        require(sha(path) == cp['files'][relative], 'Inherited implementation changed: ' + relative)
        if name in sys.modules:
            require(Path(sys.modules[name].__file__).resolve() == path, 'Foreign imported module: ' + name)
    folders = ('src', 'tools/capture_step40', 'tools/occlusion_step54',
               'tools/observations_step55', 'tools/occlusion_step59')
    for folder in reversed(folders):
        if str(root / folder) not in sys.path:
            sys.path.insert(0, str(root / folder))
    modules = {name: importlib.import_module(name) for name in cp['modules']}
    check_imported_sources(root)
    modules['capture_core'].check_dependencies(root)
    return modules


def check_imported_sources(root):
    cp = checkpoint()
    for name, relative in cp['modules'].items():
        if name in sys.modules:
            require(Path(sys.modules[name].__file__).resolve() == safe(root, relative),
                    'Wrong inherited runtime module: ' + name)
    # Transitive project imports are bound too, including the body and shoe model.
    prefixes = ('src/', 'tools/capture_step40/', 'tools/occlusion_step54/',
                'tools/observations_step55/', 'tools/occlusion_step59/')
    for module in tuple(sys.modules.values()):
        location = getattr(module, '__file__', None)
        if not location:
            continue
        try:
            relative = Path(location).resolve().relative_to(root).as_posix()
        except ValueError:
            continue
        if relative.endswith('.py') and relative.startswith(prefixes):
            require(relative in cp['files'] and sha(safe(root, relative)) == cp['files'][relative],
                    'Unbound/changed transitive implementation: ' + relative)


def build_plan(root, modules):
    d, cp = design(), checkpoint()
    rm, core = modules['recorded_motion'], modules['capture_core']
    base = read(root, cp['base_source'])
    rm.validate_recorded_clip(base, root)
    previous = read(root, 'data/pose_step63/report.json')
    require(previous['status'] == 'SINGLE_DANCER_POSE_ATLAS_VERIFIED'
            and previous['images'] == 48 and previous['joint_projection_checks'] == 1536,
            'Completed Step63 evidence required')
    original_request = rm.request_from_motion(base['motion'])
    require(d['instances']['instances'][:2] == original_request['instances'],
            'The first two accepted instances or placements changed')
    clip, receipt = rm.compile_instances(root, d['instances'])
    require(clip['fps'] == base['fps'] == 100 and len(clip['frames']) == len(base['frames']) == 1401
            and clip['stage'] == base['stage'], 'Source clock, stage, or recording length changed')
    for frame, original in zip(clip['frames'], base['frames']):
        require(frame['frame'] == original['frame'] and frame['time_seconds'] == original['time_seconds']
                and frame['people'][:2] == original['people'], 'Original recorded actor states changed')
        require([p['id'] for p in frame['people']] == ['dancer_001', 'dancer_002', 'dancer_003'],
                'Unexpected instance inventory')
        a, b = frame['people'][0], frame['people'][2]
        expected = copy.deepcopy(a)
        expected['id'] = b['id']
        # Check exactly the same arithmetic used by the compiler: recording root + declared XY.
        # validate_recorded_clip below binds every coordinate directly to the original gzip.
        expected['root_position'] = b['root_position']
        require(expected == b and a['root_position'][2] == b['root_position'][2],
                'Third instance changed rotations, Z, or other recorded physical state')
    require(rm.validate_recorded_clip(clip, root) == receipt, 'Composed source failed original-recording verification')
    bounds = modules['box_stage'].measure_geometry(clip)
    truths = [core.frame_truth(clip['frames'][f - 1], clip['fps']) for f in d['source_frames']]
    require(all(len(t['people']) == 3 and sum(len(p['joints_world_m']) for p in t['people']) == 96
                for t in truths), 'Wrong selected world-target inventory')
    plan = {'schema': 'dancemotion.step64.attribution_plan.v1',
            'design_sha256': sha(HERE / 'design.json'), 'design': d,
            'checkpoint_sha256': cp['files'], 'stage_geometry': bounds,
            'selected_timestamps_seconds': [t['time_seconds'] for t in truths],
            'source_performance_count': 2, 'source_parent_experiment_count': 1,
            'new_simulation_steps': 0, 'source_instances': 3, 'split_assignment': 'unassigned',
            'step63_visual_approval': cp['step63_visual_approval'],
            'sampled_geometry_only': True, 'learned_inference': False,
            'coupled_multi_person_physics': False}
    return plan, (clip, receipt)


def collect_return_paths(root):
    paths = set()
    for folder in (WORK, VIEW, 'data/' + CAPTURE, 'renders/' + CAPTURE):
        directory = safe(root, folder, exists=False)
        if directory.is_dir():
            paths.update(p.relative_to(root).as_posix() for p in directory.rglob('*') if p.is_file())
    for relative in (SOURCE, IMPORT, INSPECTION):
        if safe(root, relative, exists=False).is_file():
            paths.add(relative)
    return paths
