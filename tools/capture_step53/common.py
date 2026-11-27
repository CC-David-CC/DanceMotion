"""Guarded files for the lighting-only experiment; no renderer or physics."""
from __future__ import annotations
import hashlib,json,math,re
from pathlib import Path
HERE=Path(__file__).resolve().parent
REPLACED=('tools/capture_step40/capture.py','tools/capture_step40/capture_core.py','tools/capture_step40/verify.py')
ADDED=('tools/capture_step40/capture_lighting.py',)
RECEIPT='data/step53_lighting_installation.json'

def require(ok,msg):
    if not ok:raise ValueError(msg)

def encoded(v):return (json.dumps(v,indent=2,allow_nan=False)+'\n').encode()
def digest(b):return hashlib.sha256(b).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def strict_json(b):
    def pairs(items):
        d={}
        for k,v in items:
            require(k not in d,'Duplicate JSON key: '+k);d[k]=v
        return d
    def bad(v):raise ValueError('Nonfinite JSON: '+v)
    v=json.loads(b,object_pairs_hook=pairs,parse_constant=bad)
    def walk(x):
        if type(x) is float:require(math.isfinite(x),'Nonfinite JSON number')
        elif type(x) is dict:
            for y in x.values():walk(y)
        elif type(x) is list:
            for y in x:walk(y)
    walk(v);return v

def safe(root,rel,file=False):
    require(type(rel) is str and rel and '\\' not in rel,'Expected project-relative path')
    p=Path(rel);require(not p.is_absolute() and '..' not in p.parts,'Path escapes project')
    root=Path(root).resolve();q=root
    for part in p.parts:
        q/=part;require(not q.is_symlink(),'Symlink refused: '+str(q))
    q.resolve().relative_to(root)
    if file:require(q.is_file(),'Missing ordinary file: '+str(q))
    return q

def publish(p,v):
    p=Path(p);require(not p.is_symlink(),'Symlink publication refused')
    with p.open('xb') as f:f.write(v if isinstance(v,bytes) else encoded(v))

def verify_package():
    m=strict_json((HERE/'SHA256SUMS.json').read_bytes())
    actual={str(p.relative_to(HERE)) for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='SHA256SUMS.json'}
    require(actual==set(m),'Package inventory changed')
    for rel,h in m.items():require(sha(safe(HERE,rel,True))==h,'Package file changed: '+rel)
    return m

def checkpoint(root):
    cp=strict_json((HERE/'checkpoint.json').read_bytes())
    for rel,h in cp['files'].items():require(sha(safe(root,rel,True))==h,'Accepted checkpoint changed: '+rel)
    return cp

def recheck(root,hashes):
    for rel,h in hashes.items():require(sha(safe(root,rel,True))==h,'Input changed: '+rel)
