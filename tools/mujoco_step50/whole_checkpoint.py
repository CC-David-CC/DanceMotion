"""Latest accepted-source binding, explicit clock migration, and create-only IO.

The prior report is immutable. Historical study entrypoints are not rerun to load
models. Runtime binding uses the accepted Step49r2 low-level loader unchanged.
"""
from __future__ import annotations
import hashlib, importlib, json, sys
from pathlib import Path
from types import SimpleNamespace
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
RECEIPT = 'data/step50_clock_installation.json'
REPLACEMENTS = (
    'tools/mujoco_step49_r2/balance_policy.py',
    'tools/mujoco_step48/support_probe.py',
    'tools/mujoco_step46/lower_metrics.py',
)

def require(ok, message):
    if not ok: raise ValueError(message)

def digest(raw): return hashlib.sha256(raw).hexdigest()

def strict(raw):
    def pairs(items):
        result = {}
        for k,v in items:
            require(k not in result, 'Duplicate JSON key: '+k); result[k] = v
        return result
    def bad(s): raise ValueError('Nonfinite JSON value: '+s)
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=bad)

def ordinary(root, relative):
    root, rel = Path(root), Path(relative)
    require(not root.is_symlink(), 'Symlink root refused')
    require(not rel.is_absolute() and rel.parts and '..' not in rel.parts, 'Project-relative path required')
    result = root
    for part in rel.parts:
        result /= part; require(not result.is_symlink(), 'Symlink refused: '+str(result))
    result.resolve().relative_to(root.resolve())
    return result

def valid_name(name):
    require(isinstance(name,str) and name not in ('','.','..') and
            all(c.isascii() and (c.isalnum() or c in '_-.') for c in name), 'Unsafe output name')
    return name

def save_new(path, value):
    raw=(json.dumps(value,indent=2,allow_nan=False)+'\n').encode()
    with path.open('xb') as stream: stream.write(raw)

def unchanged(snapshot):
    for path,raw in snapshot.items():
        require(not Path(path).is_symlink() and Path(path).read_bytes()==raw, 'Input changed: '+path)

def package_check():
    raw=ordinary(HERE,'SHA256SUMS.json').read_bytes(); manifest=strict(raw)
    require(manifest['schema']=='dancemotion.package_hashes.v1', 'Package schema changed')
    names={p.relative_to(HERE).as_posix() for p in HERE.rglob('*')
           if p.is_file() and '__pycache__' not in p.parts and p.name!='SHA256SUMS.json'}
    require(names==set(manifest['files']), 'Package file coverage changed')
    snap={str(HERE/'SHA256SUMS.json'):raw}
    for rel,h in manifest['files'].items():
        p=ordinary(HERE,rel); raw=p.read_bytes()
        require(digest(raw)==h,'Package changed: '+rel); snap[str(p)]=raw
    return snap

def load(root, installed=True):
    root=Path(root).resolve(); snapshot=package_check()
    cp=strict((HERE/'checkpoint.json').read_bytes())
    migration=strict((HERE/'migration.json').read_bytes())
    require(set(migration['files'])==set(REPLACEMENTS),'Unexpected migration scope')
    def read(rel):
        p=ordinary(root,rel); raw=p.read_bytes(); snapshot[str(p)]=raw; return raw
    raw=read('data/mujoco_step49_r2/report.json')
    require(digest(raw)==cp['prior_report_sha256']==migration['prior_report_sha256'], 'Different accepted Step49r2 report')
    prior=strict(raw)
    require(prior['motion_status']=='BOUNDED_SUPPORT_AWARE_BEND_ESTABLISHED' and
            prior['outcome']['passed'] is True and prior['inputs_unchanged'] is True,
            'Need the completed accepted support-aware bend')
    for rel,h in cp['files'].items():
        if rel in migration['files']:
            entry=migration['files'][rel]
            require(entry['before']==h==prior['input_sha256'][rel], 'Source migration ancestor differs')
            h=entry['after'] if installed else entry['before']
        require(digest(read(rel))==h, 'Current dependency differs: '+rel)
    require(set(REPLACEMENTS)<=set(cp['files']), 'Missing migration dependency')
    if installed:
        receipt=strict(read(RECEIPT))
        require(receipt['schema']=='dancemotion.step50.clock_installation.v1' and receipt['migration']==migration,
                'Missing/changed Step50 migration receipt')
        for rel,item in migration['files'].items():
            require(digest(read(receipt['backup_directory']+'/'+rel))==item['before'], 'Original backup changed')
    xml=read('data/mujoco_step49_r2/actuated_model.xml')
    require(digest(xml)==prior['model_sha256']==cp['model_sha256'],'Mechanical model changed')
    upper=strict(read('data/mujoco_step45/report.json'))
    lower=strict(read('data/mujoco_step46/report.json'))
    require(upper['motion_status']=='BOUNDED_UPPER_BODY_COORDINATION_ESTABLISHED','Need accepted original upper-body reference')
    require(upper['model_sha256']==prior['model_sha256']==lower['model_sha256'],'Component models disagree')
    policy=strict(read('data/mujoco_step37/collision_policy.json'))
    return SimpleNamespace(root=root,snapshot=snapshot,prior=prior,upper=upper,lower=lower,xml=xml,policy=policy,migration=migration,checkpoint=cp)

def imported(root, folder, name):
    base=ordinary(root,'tools/'+folder); old=sys.modules.get(name)
    require(old is None or Path(old.__file__).resolve()==base/(name+'.py'), 'Foreign module: '+name)
    if str(base) not in sys.path: sys.path.insert(0,str(base))
    return importlib.import_module(name)

def bind_runtime(root):
    """Reuse one established loader; add clients only after its dependencies bind."""
    ck=imported(root,'mujoco_step49_r2','checkpoint')
    r=ck.bind_runtime(root)
    r.bm=imported(root,'mujoco_step49_r2','balance_math')
    r.bp=imported(root,'mujoco_step49_r2','balance_policy')
    r.solver=imported(root,'mujoco_step49_r2','bounded_lsq')
    r.native=imported(root,'mujoco_step49_r2','native_probe')
    r.qualifier=imported(root,'mujoco_step49_r2','qualify_solver')
    r.oldstudy=imported(root,'mujoco_step49_r2','balance_study')
    r.combined=imported(root,'mujoco_step45','combined_reference')
    r.torso=imported(root,'mujoco_step44','torso_study')
    r.compare=imported(root,'mujoco_step42','asymmetric_study')
    return r

def snapshot_loaded(root, snapshot):
    """Capture all project Python modules actually imported, including transitive ones."""
    root=Path(root).resolve()
    for module in tuple(sys.modules.values()):
        name=getattr(module,'__file__',None)
        if not name: continue
        p=Path(name).resolve()
        if p.suffix=='.py' and p.is_relative_to(root):
            raw=ordinary(root,p.relative_to(root)).read_bytes()
            require(str(p) not in snapshot or snapshot[str(p)]==raw,'Module changed during binding')
            snapshot[str(p)]=raw
