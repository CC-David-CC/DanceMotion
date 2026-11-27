"""Latest-receipt binding for Step49; immutable history and explicit source migration."""
from __future__ import annotations
import hashlib,importlib,json,sys
from pathlib import Path
from types import SimpleNamespace
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
REPLACEMENTS=('tools/mujoco_step36/experiment.py','tools/mujoco_step47_r2/fall_observer.py')

def require(ok,msg):
    if not ok:raise ValueError(msg)

def digest(raw):return hashlib.sha256(raw).hexdigest()

def strict(raw):
    def pairs(items):
        d={}
        for k,v in items:require(k not in d,'Duplicate JSON key: '+k);d[k]=v
        return d
    def bad(x):raise ValueError('Nonfinite JSON: '+x)
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=bad)

def ordinary(root,rel):
    rel=Path(rel);root=Path(root)
    require(not rel.is_absolute() and rel.parts and '..' not in rel.parts,'Project-relative path required')
    require(not root.is_symlink(),'Symlink root refused')
    q=root
    for part in rel.parts:q/=part;require(not q.is_symlink(),'Symlink refused: '+str(q))
    q.resolve().relative_to(root.resolve());return q

def save_new(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')

def package_check():
    raw=ordinary(HERE,'SHA256SUMS.json').read_bytes();manifest=strict(raw)
    require(manifest['schema']=='dancemotion.package_hashes.v1','Package manifest differs')
    names={p.relative_to(HERE).as_posix() for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.json','.sh','.md') and p.name!='SHA256SUMS.json'}
    require(names==set(manifest['files']),'Package coverage changed')
    snap={str(HERE/'SHA256SUMS.json'):raw}
    for rel,h in manifest['files'].items():
        p=ordinary(HERE,rel);raw=p.read_bytes();require(digest(raw)==h,'Package changed: '+rel);snap[str(p)]=raw
    return snap

def load(root,installed):
    root=Path(root).resolve();snap=package_check();cp=strict((HERE/'revision.json').read_bytes())
    def read(rel):
        p=ordinary(root,rel);raw=p.read_bytes();snap[str(p)]=raw;return raw
    raw=read('data/mujoco_step48/report.json');require(digest(raw)==cp['step48_report_sha256'],'Different Step48 checkpoint')
    prior=strict(raw)
    require(prior['support_status']=='SAMPLED_REFERENCE_SUPPORT_WITNESSES_FOUND' and prior['inputs_unchanged'] and prior['simulation_steps']==0,'Expected the accepted support probe, not a bend success')
    require(set(cp['files'])==set(REPLACEMENTS),'Unexpected source migration')
    for rel,h in prior['input_sha256'].items():
        if rel in cp['files']:
            require(h==cp['files'][rel]['before'],'Source ancestor mismatch')
            h=cp['files'][rel]['after' if installed else 'before']
        require(digest(read(rel))==h,'Checkpoint source/configuration changed: '+rel)
    xml=read('data/mujoco_step47/actuated_model.xml')
    require(digest(xml)==prior['model_sha256']==cp['model_sha256'],'Mechanics changed')
    fall_raw=read('data/mujoco_step47/report.json');fall=strict(fall_raw)
    require(fall['observation_status']=='FALL_AFTERMATH_RECORDED' and fall['inputs_unchanged'],'Need full old-controller observation')
    require(fall['model_sha256']==prior['model_sha256'] and fall['controller_channels']==prior['controller_channels'],'Old controller/model differs')
    lower=strict(read('data/mujoco_step46/report.json'))
    policy=strict(read('data/mujoco_step37/collision_policy.json'))
    if installed:
        receipt=strict(read('data/step49_runner_installation.json'))
        require(receipt.get('schema')=='dancemotion.step49.installation.v1' and receipt['migration']==cp,
                'Installed source migration receipt differs')
        for rel,entry in cp['files'].items():
            require(digest(read(receipt['backup_directory']+'/'+rel))==entry['before'],
                    'Original source backup missing or changed')
    return SimpleNamespace(root=root,snapshot=snap,prior=prior,fall=fall,lower=lower,xml=xml,policy=policy,revision=cp)

def imported(root,folder,name):
    base=ordinary(root,'tools/'+folder);old=sys.modules.get(name)
    require(old is None or Path(old.__file__).resolve()==base/(name+'.py'),'Foreign module: '+name)
    if str(base) not in sys.path:sys.path.insert(0,str(base))
    return importlib.import_module(name)

def bind_runtime(root):
    """Use the established low-level model/runner binder, not historical study entrypoints.

    Latest receipt/source migration validation occurs in load(). Historical study
    loaders correctly expect old source hashes; replaying their selection logic
    is not the job of a new experiment with a declared controller boundary.
    """
    imported(root,'mujoco_step37','collision_policy')
    q37=imported(root,'mujoco_step37','qualify_self_contact')
    context=q37.bind_project(Path(root))
    exp,control,observer,bridge,rig,pp,ground,clip,receipt,base_xml,profile,geoms,mass,snap,upper,surface=context
    jt=imported(root,'mujoco_step44','joint_timeline')
    tm=imported(root,'mujoco_step44','timeline_metrics')
    lr=imported(root,'mujoco_step46','lower_reference');lm=imported(root,'mujoco_step46','lower_metrics')
    fm=imported(root,'mujoco_step47_r2','fall_metrics');fo=imported(root,'mujoco_step47_r2','fall_observer')
    sm=imported(root,'mujoco_step48','support_math');sp=imported(root,'mujoco_step48','support_probe')
    mm=imported(root,'mujoco_step38','motion_measurements')
    return SimpleNamespace(**locals())

def unchanged(snapshot):
    for p,raw in snapshot.items():require(Path(p).read_bytes()==raw,'Input changed during execution: '+p)
