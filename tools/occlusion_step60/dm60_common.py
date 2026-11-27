"""Step60: additive, create-only orchestration of accepted capture/measurement code."""
from __future__ import annotations
import hashlib, importlib, json, math, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = 'data/occlusion_step60'
VIEW = 'renders/occlusion_step60'
CAPTURE = 'capture_step60_smoke'
RETURN = 'data/occlusion_step60_return.zip'
INSPECTION = 'data/physics_step52_inspection_report.json'
REQUEST = WORK + '/camera_request.json'
CAMERA = 'camera_occlusion_001'
FRAMES = (701, 749, 797)
PATH_FRAMES = tuple(range(701, 798, 4))
PRIOR = 'data/occlusion_step59'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def strict(raw):
    def pairs(items):
        out = {}
        for k, v in items:
            require(k not in out, 'Duplicate JSON key: ' + k)
            out[k] = v
        return out
    def bad(x):
        raise ValueError('Nonfinite JSON: ' + x)
    obj = json.loads(raw, object_pairs_hook=pairs, parse_constant=bad)
    def walk(x):
        if type(x) is float:
            require(math.isfinite(x), 'Nonfinite JSON number')
        elif isinstance(x, dict):
            for v in x.values(): walk(v)
        elif isinstance(x, list):
            for v in x: walk(v)
    walk(obj)
    return obj


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()


def digest(raw): return hashlib.sha256(raw).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''): h.update(b)
    return h.hexdigest()


def safe(root, rel, exists=True):
    require(isinstance(rel, str) and rel and '\\' not in rel and '\0' not in rel, 'Invalid path')
    p = Path(rel)
    require(not p.is_absolute() and all(s not in ('', '.', '..') for s in rel.split('/')), 'Path escape')
    out = Path(root).resolve()
    for s in p.parts:
        out /= s
        require(not out.is_symlink(), 'Symlink refused: ' + rel)
    if exists: require(out.is_file(), 'Missing input: ' + rel)
    return out


def read(root, rel): return strict(safe(root, rel).read_bytes())


def publish(path, obj):
    require(not path.is_symlink(), 'Symlink publication')
    with path.open('xb') as f:
        f.write(obj if isinstance(obj, bytes) else encoded(obj))


def recheck(root, files):
    for rel, h in files.items():
        require(sha(safe(root, rel)) == h, 'Changed input; preserve it: ' + rel)


def checkpoint(root):
    files = read(HERE, 'checkpoint.json')['files']
    recheck(root, files)
    return files


def package_check():
    files = read(HERE, 'SHA256SUMS.json')
    actual = {p.relative_to(HERE).as_posix() for p in HERE.rglob('*') if p.is_file()
              and '__pycache__' not in p.parts and p.name != 'SHA256SUMS.json'}
    require(actual == set(files), 'Package inventory changed')
    recheck(HERE, files)


def guard(root):
    for rel in (WORK, VIEW, 'data/' + CAPTURE, 'renders/' + CAPTURE, RETURN):
        require(not safe(root, rel, False).exists(), 'Output occupied; preserve it: ' + rel)


def bind(root):
    """Existing source versions and module paths are pinned; no replacements."""
    root = Path(root).resolve()
    files = read(HERE, 'checkpoint.json')['files']
    folder = root / 'tools/occlusion_step59'
    names = ('dm59_common', 'dm59_binding', 'dm59_measure', 'dm59_supervision', 'dm59_verify')
    for name in names:
        p = folder / (name + '.py')
        rel = p.relative_to(root).as_posix()
        require(files.get(rel) == sha(safe(root, rel)), 'Shared module changed: ' + rel)
        if name in sys.modules:
            require(Path(sys.modules[name].__file__).resolve() == p, 'Foreign module: ' + name)
    if str(folder) not in sys.path: sys.path.insert(0, str(folder))
    imports = {n: importlib.import_module(n) for n in names}
    m = imports['dm59_common'].bind(root)
    m.update(imports)
    return m


def accepted(root, modules):
    data = modules['dm59_binding'].inputs(root, modules, verify_hashes=False)
    report = read(root, PRIOR + '/report.json')
    require(report.get('status') == 'ORACLE_OBSTRUCTION_SEQUENCE_VERIFIED', 'Step59 not accepted')
    require(report['images_reused'] == 125 and report['world_samples'] == 25, 'Wrong accepted scope')
    native = read(root, PRIOR + '/measurements.json')
    plan = read(root, PRIOR + '/surface_plan.json')
    require(sha(safe(root, PRIOR + '/surface_plan.json')) == native['surface_plan_sha256'], 'Detached material plan')
    data['material_plan'] = plan
    data['mesh_records'] = {r['source_frame']: r for r in native['samples']}
    return data


def load_frame(root, data, modules, frame):
    r = data['mesh_records'][frame]
    require(sha(safe(root, r['mesh_file'])) == r['mesh_sha256'], 'Changed source mesh')
    ev = modules['dm59_common'].load_mesh(safe(root, r['mesh_file']))
    modules['dm59_verify'].check_sample(r, ev, data['frames'][frame], ev['registry'], modules)
    return ev


def recipe(): return read(HERE, 'design.json')
def camera_request(): return read(HERE, 'camera_request.json')
