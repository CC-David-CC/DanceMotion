"""Read accepted captures, measure occlusion, verify, publish new sidecars only."""
from __future__ import annotations
import argparse, shutil, subprocess, sys, traceback, uuid
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from dm59_common import *


def call(root,args):
    print('STEP59_EXECUTE '+' '.join(map(str,args)),flush=True)
    subprocess.run(list(map(str,args)),cwd=root,check=True)


def return_packet(root):
    report=read(root,WORK+'/report.json')
    require(report['status']=='ORACLE_OBSTRUCTION_SEQUENCE_VERIFIED','No verified measurement result')
    require(not safe(root,RETURN,False).exists(),'Return package occupied')
    hashes={p.relative_to(root).as_posix():sha(safe(root,p.relative_to(root).as_posix()))
            for rel in (WORK,VIEW) for p in safe(root,rel,False).rglob('*') if p.is_file()}
    require(not any('failure' in Path(p).name for p in hashes),'Cannot publish success over a failed run')
    for rel,h in report['output_sha256'].items(): require(hashes.get(rel)==h,'Verified output changed before packaging')
    checkpoint(root)
    with ZipFile(safe(root,RETURN,False),'x',compression=ZIP_DEFLATED) as z:
        for rel,h in sorted(hashes.items()):
            raw=safe(root,rel).read_bytes();require(digest(raw)==h,'Output changed while packaging');z.writestr(rel,raw)
        z.writestr('return_manifest.json',encoded({'schema':'dancemotion.return_manifest.v1','files':hashes,
             'prior_files_referenced_not_duplicated':read(HERE,'checkpoint.json')['files']}))
    with ZipFile(safe(root,RETURN)) as z:
        require(z.testzip() is None and set(z.namelist())==set(hashes)|{'return_manifest.json'},'Archive inventory/integrity failure')
        for rel,h in hashes.items():require(digest(z.read(rel))==h,'Archive bytes differ')
    checkpoint(root)


def record_failure(root, relative_path, phase, error):
    """Record diagnostics without overwriting evidence or masking the first error."""
    try:
        path=safe(root,relative_path,False)
        report={'status':('STEP59_EXECUTION_FAILED' if relative_path==WORK+'/failure.json'
                          else 'STEP59_PREFLIGHT_FAILED'),
                'phase':phase,'error_type':type(error).__name__,'error':str(error),
                'partial_outputs_preserved':True,'traceback':traceback.format_exc()}
        if isinstance(error,subprocess.CalledProcessError):
            report['failed_command']=[str(x) for x in error.cmd]
            report['returncode']=error.returncode
        if path.exists():
            print('STEP59_FAILURE_REPORT_PRESERVED '+str(path),flush=True)
        else:
            publish(path,report)
            print('STEP59_FAILURE_REPORT '+str(path),flush=True)
    except Exception as reporting_error:
        print('STEP59_FAILURE_REPORT_UNAVAILABLE '+str(reporting_error)+
              '; the original error remains in the setup log.',flush=True)


def run(root):
    # Occupied results belong to an earlier attempt, so do not write into them.
    guard(root)
    failure_rel='data/occlusion_step59_preflight_failure.'+uuid.uuid4().hex+'.json'
    phase='package_integrity'
    try:
        package_check()
        phase='accepted_checkpoint';checkpoint(root)
        phase='engine_prerequisite'
        blender=shutil.which('blender');require(blender is not None,'Use existing Blender 5.0.1; no installer is provided')
        require('Blender 5.0.1' in subprocess.check_output([blender,'--version'],text=True),'Expected accepted Blender 5.0.1')
        phase='input_binding'
        from dm59_binding import inputs
        modules=bind(root);data=inputs(root,modules)
        print('STEP59_ACCEPTED_INPUTS_VERIFIED images=125 source_replacements=0',flush=True)
        phase='contract_tests'
        call(root,[sys.executable,'-B',HERE/'test_step59.py','--project',root])
        phase='workflow_tests'
        call(root,[sys.executable,'-B',HERE/'test_workflow.py','--project',root])
        phase='output_allocation'
        guard(root)
        safe(root,WORK,False).mkdir(parents=True,exist_ok=False)
        # Only this invocation's newly owned measurement directory is writable.
        failure_rel=WORK+'/failure.json'
        safe(root,VIEW,False).mkdir(parents=True,exist_ok=False)
        phase='measurement_plan'
        from dm59_verify import make_plan
        publish(safe(root,WORK+'/plan.json',False),make_plan(root))
        phase='native_measurement'
        call(root,[blender,'--factory-startup','--disable-autoexec','-b','-t','2','--python-exit-code','1',
                   '--python',HERE/'dm59_native.py','--','--project',root])
        phase='independent_verification'
        call(root,[sys.executable,'-B',HERE/'dm59_verify.py','--project',root])
        phase='return_package'
        return_packet(root)
        print('STEP59_RETURN_PACKAGE_CREATED '+str(root/RETURN),flush=True)
        print('Open '+str(root/VIEW/'index.html')+'; full targets are simulator truth, not inferred or directly observed poses.',flush=True)
    except BaseException as e:
        record_failure(root,failure_rel,phase,e)
        raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',default='.');a=p.parse_args()
    try:run(Path(a.project).expanduser().resolve())
    except Exception as e:print('STEP59_STOP: '+str(e),flush=True);raise
