"""Step62: bounded view-domain experiment over an immutable recorded world."""
from __future__ import annotations
import hashlib, importlib, json, math, sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
WORK='data/framing_step62'
VIEW='renders/framing_step62'
CAPTURE='capture_step62_smoke'
RETURN='data/framing_step62_return.zip'
RECEIPT='data/step62_framing_installation.json'
INSPECTION='data/physics_step52_inspection_report.json'
BASE='data/capture_step52_sequence/annotations.json'
PRIOR='data/occlusion_step59'
REQUEST=WORK+'/camera_request.json'
SCHEDULE=WORK+'/capture_work.json'
CAMERA='camera_framing_001'
FRAMES=(701,737,749,797)
PATH_FRAMES=tuple(range(701,798,4))
FIXED=('room_NE','room_NW','room_SE','room_SW')


def require(ok,message):
    if not ok:raise ValueError(message)


def strict(raw):
    def pairs(items):
        out={}
        for k,v in items:
            require(k not in out,'Duplicate JSON key: '+k);out[k]=v
        return out
    def bad(x):raise ValueError('Nonfinite JSON: '+x)
    result=json.loads(raw,object_pairs_hook=pairs,parse_constant=bad)
    def walk(x):
        if type(x) is float:require(math.isfinite(x),'Nonfinite JSON number')
        elif isinstance(x,dict):
            for y in x.values():walk(y)
        elif isinstance(x,list):
            for y in x:walk(y)
    walk(result);return result


def encoded(x):return (json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
def digest(raw):return hashlib.sha256(raw).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def safe(root,rel,exists=True):
    require(isinstance(rel,str) and rel and '\\' not in rel and '\0' not in rel,'Invalid path')
    p=Path(rel);require(not p.is_absolute() and all(x not in ('','.','..') for x in rel.split('/')),'Path escape')
    out=Path(root).resolve()
    for x in p.parts:
        out/=x;require(not out.is_symlink(),'Symlink refused: '+rel)
    if exists:require(out.is_file(),'Missing input: '+rel)
    return out

def read(root,rel):return strict(safe(root,rel).read_bytes())
def publish(p,obj):
    require(not p.is_symlink(),'Symlink publication')
    with p.open('xb') as f:f.write(obj if isinstance(obj,bytes) else encoded(obj))

def recheck(root,files):
    for rel,h in files.items():require(sha(safe(root,rel))==h,'Changed input; preserve it: '+rel)

def package_check():
    files=read(HERE,'SHA256SUMS.json')
    actual={p.relative_to(HERE).as_posix() for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='SHA256SUMS.json'}
    require(actual==set(files),'Package inventory changed');recheck(HERE,files)

def checkpoint(root):
    """Historical evidence is immutable; only the declared source migration can differ."""
    files=read(HERE,'checkpoint.json')['files'];migration=read(HERE,'migration.json')['files']
    for rel,h in files.items():
        current=sha(safe(root,rel));allowed={h}
        if rel in migration:allowed.add(migration[rel]['after'])
        require(current in allowed,'Changed checkpoint; preserve it: '+rel)
    return files

def guard(root):
    for rel in (WORK,VIEW,'data/'+CAPTURE,'renders/'+CAPTURE,RETURN):
        require(not safe(root,rel,False).exists(),'Output occupied; preserve it: '+rel)

def bind(root):
    root=Path(root).resolve();hashes=read(HERE,'checkpoint.json')['files'].copy()
    hashes.update({r:v['after'] for r,v in read(HERE,'migration.json')['files'].items()})
    folders=['src','tools/capture_step40','tools/observations_step55','tools/observations_step56',
             'tools/occlusion_step54','tools/occlusion_step59','tools/occlusion_step60']
    names=['capture_core','capture_schedule','capture_cameras','capture_lighting','capture','inspection_scene',
           'kinematics','surface_geometry','stage_scene','lighting_study','mesh_rays','first_surface',
           'dm55_io','dm55_catalog','dm56_temporal','dm54_common','dm54_geometry','dm54_native',
           'dm59_common','dm59_binding','dm59_measure','dm59_supervision','dm59_verify','dm60_common']
    paths={}
    for name in names:
        matches=[root/f/(name+'.py') for f in folders if (root/f/(name+'.py')).is_file()]
        require(len(matches)==1,'Missing/ambiguous shared module: '+name);p=matches[0];rel=p.relative_to(root).as_posix()
        require(sha(safe(root,rel))==hashes[rel],'Shared source changed: '+rel)
        if name in sys.modules:require(Path(sys.modules[name].__file__).resolve()==p,'Foreign module: '+name)
        paths[name]=p
    for folder in reversed(folders):
        if str(root/folder) not in sys.path:sys.path.insert(0,str(root/folder))
    modules={name:importlib.import_module(name) for name in names}
    for name,m in modules.items():require(Path(m.__file__).resolve()==paths[name],'Foreign imported module: '+name)
    return modules

def accepted(root,modules):
    require(read(root,'data/occlusion_step61/report.json')['status']=='CROSS_PERSON_OCCLUSION_SEQUENCE_VERIFIED','Accepted Step61 result required')
    return modules['dm60_common'].accepted(root,modules)

def request():return read(HERE,'camera_request.json')
def design():return read(HERE,'design.json')
def work_request(root):
    base=read(root,BASE)
    return {'schema':'dancemotion.capture_work_request.v1','source_manifest':base['source_manifest'],
            'source_sha256':base['input_sha256'][base['source_manifest']],'source_fps':100,
            'source_frames':list(FRAMES),'presentation_fps':None,'camera_order':[CAMERA]}

def request_bundle(root,modules):
    c=modules['capture_core'];rep=read(root,INSPECTION);clip=read(root,rep['source_manifest'])
    b={'root':root,'report':rep,'report_relative':INSPECTION,'source_relative':rep['source_manifest'],
       'blend_relative':rep['blend_file'],'clip':clip,'selected':[clip['frames'][f-1] for f in FRAMES],
       'input_sha256':{INSPECTION:sha(safe(root,INSPECTION))},'plan':modules['inspection_scene'].plan_scene(clip),
       'recording':{},'capture_lighting':None,'lighting_request_file':None,'camera_request_file':REQUEST,
       'schedule_file':SCHEDULE,'capture_schedule':modules['capture_schedule'].build_schedule([clip['frames'][f-1] for f in FRAMES],100,camera_order=[CAMERA])}
    b['camera_request']=modules['capture_cameras'].validate_request(request(),b)
    for rel in (b['source_relative'],REQUEST,SCHEDULE,request()['baseline_annotations']):
        if safe(root,rel,False).is_file():b['input_sha256'][rel]=sha(safe(root,rel))
    return b
