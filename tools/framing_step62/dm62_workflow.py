"""Bounded capture, fail-closed publication, and independently rechecked geometry."""
from __future__ import annotations
import argparse,os,shutil,subprocess,sys,tempfile,traceback
from zipfile import ZipFile,ZIP_DEFLATED
from dm62_common import *


def call(root,argv):
    print('STEP62_EXECUTE '+' '.join(map(str,argv)),flush=True)
    subprocess.run(list(map(str,argv)),cwd=root,check=True)


def failure(root,error,owned):
    doc={'status':'STEP62_EXECUTION_FAILED' if owned else 'STEP62_PREFLIGHT_FAILED','error_type':type(error).__name__,
         'error':str(error),'traceback':traceback.format_exc(),'partial_outputs_preserved':True}
    try:
        if owned:p=safe(root,WORK+'/failure.json',False);publish(p,doc)
        else:
            fd,name=tempfile.mkstemp(prefix='framing_step62_preflight_failure.',suffix='.json',dir=safe(root,'data',False));p=Path(name)
            with os.fdopen(fd,'wb') as f:f.write(encoded(doc))
        print('STEP62_FAILURE_REPORT '+str(p),flush=True)
    except Exception as secondary:
        print('STEP62_DIAGNOSTIC_WRITE_FAILED '+str(secondary)+'; original exception retained',file=sys.stderr,flush=True)


def return_packet(root):
    checkpoint(root);report=read(root,WORK+'/report.json');require(report['status']=='PARTIAL_EMPTY_VIEW_SMOKE_VERIFIED','Completed result required')
    files={}
    folders=[WORK,VIEW,'data/'+CAPTURE,'renders/'+CAPTURE,read(root,RECEIPT)['backup_directory']]
    for folder in folders:
        for p in safe(root,folder,False).rglob('*'):
            if p.is_file():
                require('failure' not in p.name,'Failed evidence cannot be packaged as success')
                rel=p.relative_to(root).as_posix();files[rel]=sha(safe(root,rel))
    files[RECEIPT]=sha(safe(root,RECEIPT))
    require(all(files.get(r)==h for r,h in report['output_sha256'].items()),'Verified file changed')
    prior={r:sha(safe(root,r)) for r in read(HERE,'checkpoint.json')['files']}
    with ZipFile(safe(root,RETURN,False),'x',compression=ZIP_DEFLATED) as z:
        for rel,h in sorted(files.items()):
            raw=safe(root,rel).read_bytes();require(digest(raw)==h,'Changed during return packaging');z.writestr(rel,raw)
        z.writestr('return_manifest.json',encoded({'schema':'dancemotion.return_manifest.v1','files':files,
                    'prior_files_referenced_not_duplicated':prior,'declared_source_migration':read(HERE,'migration.json')}))
    with ZipFile(safe(root,RETURN)) as z:
        require(z.testzip() is None and set(z.namelist())==set(files)|{'return_manifest.json'},'Return inventory failure')
        require(all(digest(z.read(r))==h for r,h in files.items()),'Return content mismatch')
    checkpoint(root)


def run(root):
    guard(root);owned=False
    try:
        package_check();checkpoint(root)
        blender=shutil.which('blender');require(blender is not None,'Use the existing Blender executable')
        require('Blender 5.0.1' in subprocess.check_output([blender,'--version'],text=True),'Use accepted Blender 5.0.1')
        from dm62_install import install
        install(root)
        modules=bind(root);data=accepted(root,modules)
        from dm62_measure import qualification,verify_batch,measure
        q=qualification(root,data,modules)
        print('STEP62_COPIED_MESH_FRAMING_QUALIFIED path_samples=25 captures=4',flush=True)
        guard(root);safe(root,WORK,False).mkdir(parents=True,exist_ok=False);owned=True
        safe(root,VIEW,False).mkdir(parents=True,exist_ok=False)
        publish(safe(root,WORK+'/qualification.json',False),q)
        publish(safe(root,REQUEST,False),safe(HERE,'camera_request.json').read_bytes())
        publish(safe(root,SCHEDULE,False),work_request(root))
        call(root,[blender,'--factory-startup','--disable-autoexec','-b','-t','2','--python-exit-code','1',
                   '--python','tools/capture_step40/capture.py','--','--project',root,'--inspection-report',INSPECTION,
                   '--output-name',CAPTURE,'--schedule',SCHEDULE,'--camera-request',REQUEST])
        call(root,[sys.executable,'-B','tools/capture_step40/verify.py','--project',root,'--output-name',CAPTURE])
        ann,_=verify_batch(root,data,modules);measure(root,data,modules,ann)
        call(root,[sys.executable,'-B',HERE/'dm62_verify.py','--project',root]);return_packet(root)
        print('STEP62_RETURN_PACKAGE_CREATED '+str(root/RETURN),flush=True)
        print('Open '+str(root/VIEW/'index.html')+'; four stills, not learned inference or continuous video.',flush=True)
    except BaseException as error:
        failure(root,error,owned);raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',default='.');a=p.parse_args()
    try:run(Path(a.project).expanduser().resolve())
    except BaseException as error:
        print('STEP62_STOP: '+str(error),file=sys.stderr,flush=True);raise
