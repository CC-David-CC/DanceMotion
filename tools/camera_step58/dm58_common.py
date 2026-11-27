"""Step 58 bindings and create-only files. No native engine or network imports."""
from __future__ import annotations
import hashlib, importlib, json, math, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = 'data/camera_step58'
VIEW = 'renders/camera_step58'
CAPTURE = 'capture_step58_missing'
RETURN = 'data/camera_step58_return.zip'
RECEIPT = 'data/step58_capture_work_installation.json'
REQUEST = 'data/camera_step57/camera_request.json'
SCHEDULE = WORK + '/capture_work.json'
INSPECTION = 'data/physics_step52_inspection_report.json'
BASE = 'data/capture_step52_sequence/annotations.json'
SMOKE = 'data/capture_step57_smoke/annotations.json'
FRAMES = tuple(range(701, 798, 4))
REUSED_FRAMES = (701, 749, 797)
MISSING_FRAMES = tuple(f for f in FRAMES if f not in REUSED_FRAMES)
CAMERA = 'camera_mobile_001'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def strict(raw):
    def pairs(items):
        result = {}
        for k, v in items:
            require(k not in result, 'Duplicate JSON key: ' + k)
            result[k] = v
        return result
    def bad(value):
        raise ValueError('Nonfinite JSON: ' + value)
    value = json.loads(raw, object_pairs_hook=pairs, parse_constant=bad)
    def walk(v):
        if isinstance(v, float): require(math.isfinite(v), 'Nonfinite number')
        elif isinstance(v, dict):
            for child in v.values(): walk(child)
        elif isinstance(v, list):
            for child in v: walk(child)
    walk(value)
    return value


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def digest(raw): return hashlib.sha256(raw).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''): h.update(block)
    return h.hexdigest()


def safe(root, rel, exists=True):
    require(isinstance(rel, str) and rel and '\\' not in rel and '\0' not in rel, 'Invalid path')
    p = Path(rel)
    require(not p.is_absolute() and p.as_posix() == rel and all(s not in ('', '.', '..') for s in rel.split('/')), 'Path escape')
    result = Path(root).resolve()
    for part in p.parts:
        result /= part
        require(not result.is_symlink(), 'Symlink refused: ' + rel)
    if exists: require(result.is_file(), 'Missing input: ' + rel)
    return result


def read(root, rel): return strict(safe(root, rel).read_bytes())


def publish(path, value):
    require(not path.is_symlink(), 'Symlink publication')
    with path.open('xb') as f: f.write(value if isinstance(value, bytes) else encoded(value))


def recheck(root, files):
    for rel, h in files.items(): require(sha(safe(root, rel)) == h, 'Changed input; preserve it: ' + rel)


def package_check():
    files = read(HERE, 'SHA256SUMS.json')
    require(set(files) == {p.relative_to(HERE).as_posix() for p in HERE.rglob('*')
                          if p.is_file() and '__pycache__' not in p.parts and p.name != 'SHA256SUMS.json'},
            'Package inventory differs')
    recheck(HERE, files)


def checkpoint(root):
    cp = read(HERE, 'checkpoint.json')
    require(cp['schema'] == 'dancemotion.step58.accepted_inputs.v1', 'Wrong checkpoint schema')
    recheck(root, cp['files'])
    return cp['files']


def bind(root):
    """Pin module locations and bytes; shared readers and projection stay authoritative."""
    root = Path(root).resolve()
    cp = read(HERE, 'checkpoint.json')['files']
    migration = read(HERE, 'migration.json')['files']
    expected = dict(cp)
    expected.update({r: v['after'] for r, v in migration.items()})
    folders = [root/'tools/capture_step40', root/'src', root/'tools/observations_step55', root/'tools/observations_step56']
    for folder in reversed(folders):
        if str(folder) not in sys.path: sys.path.insert(0, str(folder))
    names = ['capture_core', 'capture_schedule', 'capture_cameras', 'dm55_io', 'dm55_catalog', 'dm56_temporal']
    for name in names:
        path = next((f/(name+'.py') for f in folders if (f/(name+'.py')).is_file()), None)
        require(path is not None, 'Missing shared module: ' + name)
        rel = path.relative_to(root).as_posix()
        require(sha(safe(root, rel)) == expected[rel], 'Shared module changed: ' + rel)
        if name in sys.modules:
            require(Path(sys.modules[name].__file__).resolve() == path.resolve(), 'Foreign shared module: ' + name)
    return {name: importlib.import_module(name) for name in names}


def guard(root):
    for rel in (WORK, VIEW, 'data/'+CAPTURE, 'renders/'+CAPTURE, RETURN):
        require(not safe(root, rel, False).exists(), 'Output occupied; preserve it: ' + rel)


def work_request(root):
    m = read(root, BASE)
    require(m['selected_source_frames'] == list(FRAMES), 'Accepted clock changed')
    return {'schema': 'dancemotion.capture_work_request.v1', 'source_manifest': m['source_manifest'],
            'source_sha256': m['input_sha256'][m['source_manifest']], 'source_fps': 100,
            'source_frames': list(MISSING_FRAMES), 'presentation_fps': None, 'camera_order': [CAMERA]}


def plan(root):
    return {'schema': 'dancemotion.step58.plan.v1', 'new_rgb_images': 22, 'reused_rgb_images': 103,
            'frames': list(FRAMES), 'reused_mobile_frames': list(REUSED_FRAMES),
            'new_mobile_frames': list(MISSING_FRAMES), 'camera': CAMERA,
            'request': REQUEST, 'request_sha256': sha(safe(root, REQUEST)),
            'presentation_fps': 25, 'presentation_duration_seconds': 1.0,
            'world_samples': 25, 'streams': 5, 'people': 2, 'joint_projections': 8000,
            'representation': 'Reference-only union of verified fixed, mobile-smoke, and missing-frame captures.',
            'interpolation': 'none', 'source_replacements': sorted(read(HERE, 'migration.json')['files']),
            'original_scene_saved': False, 'physics_steps': 0, 'first_surface_status': 'not_measured'}
