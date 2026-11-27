"""Step61 boundaries: immutable dependencies, create-only outputs, one shared engine."""
from __future__ import annotations
import hashlib
import importlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = 'data/occlusion_step61'
VIEW = 'renders/occlusion_step61'
CAPTURE = 'capture_step61_missing'
RETURN = 'data/occlusion_step61_return.zip'
REQUEST = 'data/occlusion_step60/camera_request.json'
SCHEDULE = WORK + '/capture_work.json'
INSPECTION = 'data/physics_step52_inspection_report.json'
BASE = 'data/capture_step52_sequence/annotations.json'
SMOKE = 'data/capture_step60_smoke/annotations.json'
CAMERA = 'camera_occlusion_001'
FRAMES = tuple(range(701, 798, 4))
REUSED_FRAMES = (701, 749, 797)
MISSING_FRAMES = tuple(f for f in FRAMES if f not in REUSED_FRAMES)
FIXED = ('room_NE', 'room_NW', 'room_SE', 'room_SW')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def strict(raw):
    def pairs(items):
        obj = {}
        for k, v in items:
            require(k not in obj, 'Duplicate JSON key: ' + k)
            obj[k] = v
        return obj
    def bad(value):
        raise ValueError('Nonfinite JSON: ' + value)
    value = json.loads(raw, object_pairs_hook=pairs, parse_constant=bad)
    def walk(v):
        if type(v) is float:
            require(math.isfinite(v), 'Nonfinite JSON number')
        elif isinstance(v, dict):
            for child in v.values(): walk(child)
        elif isinstance(v, list):
            for child in v: walk(child)
    walk(value)
    return value


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()


def digest(raw): return hashlib.sha256(raw).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''): h.update(block)
    return h.hexdigest()


def safe(root, rel, exists=True):
    require(isinstance(rel, str) and rel and '\\' not in rel and '\0' not in rel, 'Invalid path')
    p = Path(rel)
    require(not p.is_absolute() and all(x not in ('', '.', '..') for x in rel.split('/')), 'Path escape')
    out = Path(root).resolve()
    for part in p.parts:
        out /= part
        require(not out.is_symlink(), 'Symlink refused: ' + rel)
    if exists: require(out.is_file(), 'Missing input: ' + rel)
    return out


def read(root, rel): return strict(safe(root, rel).read_bytes())


def publish(path, obj):
    require(not path.is_symlink(), 'Symlink publication')
    with path.open('xb') as f: f.write(obj if isinstance(obj, bytes) else encoded(obj))


def recheck(root, files):
    for rel, h in files.items():
        require(sha(safe(root, rel)) == h, 'Changed input; preserve it: ' + rel)


def checkpoint(root):
    files = read(HERE, 'checkpoint.json')['files']
    recheck(root, files)
    return files


def package_check():
    files = read(HERE, 'SHA256SUMS.json')
    actual = {p.relative_to(HERE).as_posix() for p in HERE.rglob('*')
              if p.is_file() and '__pycache__' not in p.parts and p.name != 'SHA256SUMS.json'}
    require(actual == set(files), 'Package inventory changed')
    recheck(HERE, files)


def guard(root):
    for rel in (WORK, VIEW, 'data/' + CAPTURE, 'renders/' + CAPTURE, RETURN):
        require(not safe(root, rel, False).exists(), 'Output occupied; preserve it: ' + rel)


def bind(root):
    """Reuse the unchanged Step60/59 dependency graph; forbid foreign modules."""
    folder = Path(root).resolve() / 'tools/occlusion_step60'
    files = read(HERE, 'checkpoint.json')['files']
    names = ('dm60_common', 'dm60_plan')
    for name in names:
        rel = 'tools/occlusion_step60/' + name + '.py'
        require(sha(safe(root, rel)) == files[rel], 'Shared source changed: ' + rel)
        if name in sys.modules:
            require(Path(sys.modules[name].__file__).resolve() == folder / (name + '.py'), 'Foreign module: ' + name)
    if str(folder) not in sys.path: sys.path.insert(0, str(folder))
    common = importlib.import_module('dm60_common')
    modules = common.bind(root)
    modules.update({'dm60_common': common, 'dm60_plan': importlib.import_module('dm60_plan')})
    return modules


def load_catalog(root, folder, modules):
    registry = read(root, folder + '/artifacts.json')
    require(registry['schema'] == 'dancemotion.artifact_registry.v1', 'Unknown registry')
    return modules['dm55_catalog'].Catalog(read(root, folder + '/observations.json'),
        read(root, folder + '/supervision.json'), registry['items'])


def accepted(root, modules):
    data = modules['dm60_common'].accepted(root, modules)
    require(read(root, 'data/occlusion_step60/report.json')['status'] == 'CROSS_PERSON_OCCLUSION_SMOKE_VERIFIED',
            'Accepted Step60 smoke result required')
    data['prior_catalog'] = load_catalog(root, 'data/occlusion_step59', modules)
    data['smoke_catalog'] = load_catalog(root, 'data/occlusion_step60', modules)
    data['smoke'] = read(root, SMOKE)
    data['design'] = modules['dm60_common'].recipe()
    require(read(root, REQUEST) == modules['dm60_common'].camera_request(), 'Accepted camera request changed')
    require(data['smoke']['selected_source_frames'] == list(REUSED_FRAMES), 'Wrong accepted partition')
    require(data['smoke']['camera_order'] == [CAMERA], 'Wrong accepted moving camera')
    return data


def work_request(root):
    original = read(root, BASE)
    require(original['selected_source_frames'] == list(FRAMES), 'Original sequence changed')
    return {'schema': 'dancemotion.capture_work_request.v1', 'source_manifest': original['source_manifest'],
            'source_sha256': original['input_sha256'][original['source_manifest']], 'source_fps': 100,
            'source_frames': list(MISSING_FRAMES), 'presentation_fps': None, 'camera_order': [CAMERA]}


def plan(root):
    return {'schema': 'dancemotion.step61.plan.v1', 'frames': list(FRAMES),
            'missing_frames': list(MISSING_FRAMES), 'reused_occlusion_frames': list(REUSED_FRAMES),
            'camera': CAMERA, 'camera_request': REQUEST, 'camera_request_sha256': sha(safe(root, REQUEST)),
            'design_sha256': sha(safe(root, 'tools/occlusion_step60/design.json')),
            'new_rgb_images': 22, 'reused_rgb_images': 103, 'new_joint_queries': 1408,
            'new_surface_queries': 18216, 'source_replacements': [], 'physics_steps': 0,
            'presentation_fps': 25, 'presentation_duration_seconds': 1.0,
            'exposure_interpolation': 'none', 'scope': 'Sampled sequence, not continuous-time visibility certification.'}
