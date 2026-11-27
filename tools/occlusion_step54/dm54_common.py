"""Step 54 file boundaries. Existing project data is read-only."""
from __future__ import annotations
import gzip
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
WORK = 'data/occlusion_step54'
VIEW = 'renders/occlusion_step54'
RETURN = 'data/occlusion_step54_return.zip'
FRAMES = (401, 751, 1101)
PROFILES = ('single_small', 'single_soft', 'neutral')
CAPTURES = ('capture_step52_ten_smoke', 'capture_step53_single_soft', 'capture_step53_neutral')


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
    def bad(s):
        raise ValueError('Nonfinite JSON constant: ' + s)
    value = json.loads(raw, object_pairs_hook=pairs, parse_constant=bad)
    def walk(v):
        if type(v) is float:
            require(math.isfinite(v), 'Nonfinite JSON number')
        elif isinstance(v, dict):
            for x in v.values(): walk(x)
        elif isinstance(v, list):
            for x in v: walk(x)
    walk(value)
    return value


def encoded(v):
    return (json.dumps(v, sort_keys=True, ensure_ascii=True, allow_nan=False,
                       separators=(',', ':')) + '\n').encode()


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def safe(root, rel, exists=True):
    root = Path(root).resolve()
    require(isinstance(rel, str) and rel and '\\' not in rel, 'Invalid relative path')
    p = Path(rel)
    require(not p.is_absolute() and '..' not in p.parts and p.parts, 'Path escapes project')
    q = root
    for part in p.parts:
        q /= part
        require(not q.is_symlink(), 'Symlink refused: ' + str(q))
    q.resolve().relative_to(root)
    if exists: require(q.is_file(), 'Missing ordinary file: ' + str(q))
    return q


def publish(path, value):
    p = Path(path)
    require(not p.is_symlink(), 'Symlink publication refused')
    with p.open('xb') as f:
        f.write(value if isinstance(value, bytes) else encoded(value))


def save_gzip(path, value):
    publish(path, gzip.compress(encoded(value), compresslevel=6, mtime=0))


def load_gzip(path, limit=96*1024*1024):
    with gzip.open(path, 'rb') as f:
        raw = f.read(limit + 1)
    require(len(raw) <= limit, 'Mesh evidence exceeds declared size budget')
    return strict(raw)


def recheck(root, hashes):
    for rel, digest in hashes.items():
        require(sha(safe(root, rel)) == digest, 'Changed bound input: ' + rel)


def verify_package():
    expected = strict((HERE/'SHA256SUMS.json').read_bytes())
    files = {p.relative_to(HERE).as_posix() for p in HERE.rglob('*') if p.is_file()
             and '__pycache__' not in p.parts and p.name != 'SHA256SUMS.json'}
    require(files == set(expected), 'Package file inventory differs')
    for rel, digest in expected.items():
        require(sha(safe(HERE, rel)) == digest, 'Package file changed: ' + rel)
    return expected


def bind_shared(root):
    """Use installed shared code, and reject accidental imports from other steps."""
    root = Path(root).resolve()
    deps = strict((HERE/'dependencies.json').read_bytes())
    recheck(root, deps)
    for rel in ('src', 'tools/capture_step40'):
        p = str(root/rel)
        if p not in sys.path: sys.path.insert(0, p)
    modules = {}
    names = ('capture_core', 'capture_lighting', 'capture_schedule', 'inspection_scene',
             'kinematics', 'surface_geometry', 'body_geometry', 'shoe_geometry',
             'recorded_motion', 'stage_scene', 'stage_lighting', 'lighting_study',
             'first_surface', 'mesh_rays')
    for name in names:
        m = importlib.import_module(name)
        directory = 'tools/capture_step40' if name.startswith('capture_') else 'src'
        require(Path(m.__file__).resolve() == (root/directory/(name+'.py')).resolve(),
                'Foreign imported module: ' + name)
        modules[name] = m
    return modules
