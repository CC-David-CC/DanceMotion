"""Create-only Step59 file boundaries; no installation or native imports."""
from __future__ import annotations
import gzip, hashlib, importlib, json, math, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = 'data/occlusion_step59'
VIEW = 'renders/occlusion_step59'
RETURN = 'data/occlusion_step59_return.zip'
SOURCE = 'data/camera_step58'
FRAMES = tuple(range(701, 798, 4))


def require(ok, message):
    if not ok: raise ValueError(message)


def strict(raw):
    def pairs(items):
        result = {}
        for k,v in items:
            require(k not in result, 'Duplicate JSON key: '+k); result[k]=v
        return result
    def bad(x): raise ValueError('Nonfinite JSON: '+x)
    obj=json.loads(raw, object_pairs_hook=pairs, parse_constant=bad)
    def walk(v):
        if type(v) is float: require(math.isfinite(v),'Nonfinite JSON number')
        elif isinstance(v,dict):
            for child in v.values(): walk(child)
        elif isinstance(v,list):
            for child in v: walk(child)
    walk(obj); return obj


def encoded(obj): return (json.dumps(obj, sort_keys=True, separators=(',',':'), allow_nan=False)+'\n').encode()
def digest(raw): return hashlib.sha256(raw).hexdigest()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()


def safe(root,rel,exists=True):
    require(isinstance(rel,str) and rel and '\\' not in rel and '\0' not in rel,'Invalid path')
    p=Path(rel)
    require(not p.is_absolute() and all(x not in ('','.','..') for x in rel.split('/')),'Path escape')
    out=Path(root).resolve()
    for part in p.parts:
        out/=part; require(not out.is_symlink(),'Symlink refused: '+rel)
    if exists: require(out.is_file(),'Missing input: '+rel)
    return out


def read(root,rel): return strict(safe(root,rel).read_bytes())
def publish(path,obj):
    require(not path.is_symlink(),'Symlink publication')
    with path.open('xb') as f: f.write(obj if isinstance(obj,bytes) else encoded(obj))
def save_mesh(path,obj): publish(path,gzip.compress(encoded(obj),compresslevel=6,mtime=0))
def load_mesh(path):
    with gzip.open(path,'rb') as f: raw=f.read(96*1024*1024+1)
    require(len(raw)<=96*1024*1024,'Mesh size budget exceeded')
    return strict(raw)
def recheck(root,hashes):
    for rel,h in hashes.items(): require(sha(safe(root,rel))==h,'Changed bound input: '+rel)
def package_check():
    hashes=read(HERE,'SHA256SUMS.json')
    actual={p.relative_to(HERE).as_posix() for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='SHA256SUMS.json'}
    require(actual==set(hashes),'Package inventory changed'); recheck(HERE,hashes)
def checkpoint(root):
    hashes=read(HERE,'checkpoint.json')['files']; recheck(root,hashes); return hashes

def guard(root):
    for rel in (WORK,VIEW,RETURN): require(not safe(root,rel,False).exists(),'Output occupied; preserve it: '+rel)


def bind(root):
    """One installed projector/intersector/reader, pinned to inspected sources."""
    root=Path(root).resolve(); hashes=read(HERE,'checkpoint.json')['files']
    folders=['src','tools/capture_step40','tools/observations_step55','tools/observations_step56','tools/occlusion_step54']
    names=['capture_core','capture_schedule','capture_cameras','capture_lighting','capture',
           'inspection_scene','kinematics','surface_geometry','stage_scene','lighting_study',
           'mesh_rays','first_surface','dm55_catalog','dm55_io','dm56_temporal','dm54_geometry','dm54_native']
    paths={}
    for name in names:
        matches=[root/f/(name+'.py') for f in folders if (root/f/(name+'.py')).is_file()]
        require(len(matches)==1,'Ambiguous/missing module: '+name); p=matches[0];rel=p.relative_to(root).as_posix()
        require(hashes.get(rel)==sha(safe(root,rel)),'Shared module changed: '+rel)
        if name in sys.modules:require(Path(sys.modules[name].__file__).resolve()==p,'Foreign shared module: '+name)
        paths[name]=p
    for folder in reversed(folders):
        if str(root/folder) not in sys.path:sys.path.insert(0,str(root/folder))
    modules={name:importlib.import_module(name) for name in names}
    for name,m in modules.items():require(Path(m.__file__).resolve()==paths[name],'Foreign module after binding: '+name)
    return modules
