"""Step57 file bindings. No native engine import or project mutation on import."""
from __future__ import annotations
import hashlib,json,sys,importlib,os
from pathlib import Path
HERE=Path(__file__).resolve().parent
WORK='data/camera_step57'
VIEW='renders/camera_step57'
CAPTURE='capture_step57_smoke'
REQUEST=WORK+'/camera_request.json'
REPORT='data/physics_step52_inspection_report.json'
BASE='data/capture_step52_sequence/annotations.json'
FRAMES=(701,749,797)
CAMERA='camera_mobile_001'
RETURN='data/camera_step57_return.zip'

def require(ok,message):
    if not ok:raise ValueError(message)

def strict(raw):
    def pairs(items):
        d={}
        for k,v in items:require(k not in d,'Duplicate JSON key');d[k]=v
        return d
    def bad(x):raise ValueError('Nonfinite JSON constant')
    v=json.loads(raw,object_pairs_hook=pairs,parse_constant=bad)
    def walk(x):
        if type(x) is float:
            import math
            require(math.isfinite(x),'Nonfinite value')
        elif isinstance(x,dict):
            for y in x.values():walk(y)
        elif isinstance(x,list):
            for y in x:walk(y)
    walk(v);return v

def encoded(v):return (json.dumps(v,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
def digest(raw):return hashlib.sha256(raw).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def safe(root,rel,exists=True):
    require(isinstance(rel,str) and rel and '\\' not in rel,'Invalid relative path')
    p=Path(rel);require(not p.is_absolute() and p.as_posix()==rel and all(x not in ('','.','..') for x in rel.split('/')),'Path escape')
    current=Path(root).resolve()
    for x in p.parts:current/=x;require(not current.is_symlink(),'Symlink refused: '+rel)
    if exists:require(current.is_file(),'Missing input: '+rel)
    return current

def publish(p,value):
    require(not p.is_symlink(),'Symlink publication')
    with p.open('xb') as f:f.write(value if isinstance(value,bytes) else encoded(value))
def recheck(root,files):
    for rel,h in files.items():require(sha(safe(root,rel))==h,'Changed input; preserve it: '+rel)
def package_check():
    m=strict((HERE/'SHA256SUMS.json').read_bytes());recheck(HERE,m);return m

def bind(root,*,payload=False):
    root=Path(root).resolve();cp=strict((HERE/'checkpoint.json').read_bytes())
    migration=strict((HERE/'migration.json').read_bytes())
    # One dependency authority per installed module, checked before import.
    paths=[HERE/'payload' if payload else root/'tools/capture_step40',root/'src',root/'tools/observations_step55',root/'tools/observations_step56']
    for folder in reversed(paths):
        if str(folder) not in sys.path:sys.path.insert(0,str(folder))
    names=['capture_core','capture_cameras','dm55_io','dm55_catalog','dm55_adapter','dm56_temporal']
    for n in names:
        p=next((folder/(n+'.py') for folder in paths if (folder/(n+'.py')).is_file()),None)
        require(p is not None,'Missing module '+n)
        if p.is_relative_to(HERE): wanted=digest((HERE/'payload'/(n+'.py')).read_bytes())
        else:
            rel=p.relative_to(root).as_posix()
            wanted=migration['files'][rel]['after'] if rel in migration['files'] else cp['files'][rel]
        require(sha(p)==wanted,'Module source changed: '+n)
        if n in sys.modules:require(Path(sys.modules[n].__file__).resolve()==p.resolve(),'Foreign module '+n)
    return {n:importlib.import_module(n) for n in names}

def checkpoint(root):
    cp=strict((HERE/'checkpoint.json').read_bytes());recheck(root,cp['files']);return cp['files']

def make_request(root):
    base=strict(safe(root,BASE).read_bytes());report=strict(safe(root,REPORT).read_bytes())
    times=[f['time_seconds'] for f in base['frames']]
    optics={k:v for k,v in report['fixed_cameras']['room_SE'].items() if k!='matrix_world'}
    return {'schema':'dancemotion.capture_camera_request.v1','source_manifest':report['source_manifest'],
        'source_sha256':report['source_sha256'],'inspection_report':REPORT,'inspection_report_sha256':sha(safe(root,REPORT)),
        'baseline_annotations':BASE,'baseline_annotations_sha256':sha(safe(root,BASE)),
        'camera_order':[CAMERA],'added_cameras':[{'id':CAMERA,'optics':optics,
        'trajectory':{'schema':'dancemotion.fixed_target_quintic_translation.v1','target_m':[0.,0.,1.],
        'knots':[{'time_seconds':times[i],'location_m':pos} for i,pos in
                 [(0,[4.,-4.,2.2]),(4,[4.,-4.,2.2]),(20,[3.4,-4.,2.2]),(24,[3.4,-4.,2.2])]]}}]}

def check_request_math(root,request,modules):
    c=modules['capture_core'];cams=modules['capture_cameras']
    report=strict(safe(root,REPORT).read_bytes());clip=strict(safe(root,report['source_manifest']).read_bytes())
    base=strict(safe(root,BASE).read_bytes());selected=[clip['frames'][i-1] for i in FRAMES]
    b={'root':root,'report':report,'report_relative':REPORT,'source_relative':report['source_manifest'],
       'clip':clip,'selected':selected,'input_sha256':{REPORT:sha(safe(root,REPORT))}}
    b['camera_request']=cams.validate_request(request,b)
    return cams.sampled_clearance(b,[clip['frames'][f['source_sample_index']] for f in base['frames']])


def make_plan(math_check):
    files=strict((HERE/'migration.json').read_bytes())['files']
    return {'schema':'dancemotion.step57.plan.v1','new_rgb_images':3,'fixed_images_reused':12,
            'frames':list(FRAMES),'camera':CAMERA,'sampled_geometry':math_check,
            'camera_motion_description':'0.6 m horizontal translation at z=2.2 m; fixed look-at point; quintic stop/move/stop.',
            'native_scene_saved':False,
            'source_replacements':[rel for rel,item in files.items() if item['before'] is not None],
            'source_additions':[rel for rel,item in files.items() if item['before'] is None]}
