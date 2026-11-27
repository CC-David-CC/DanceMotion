"""Render only missing samples through the installed shared capture engine."""
from __future__ import annotations
import argparse, shutil, subprocess, sys, traceback
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from dm58_common import *


def call(root, argv):
    print('STEP58_EXECUTE '+' '.join(map(str,argv)),flush=True)
    subprocess.run([str(x) for x in argv],cwd=root,check=True)


def return_packet(root):
    report=read(root,WORK+'/report.json')
    require(report.get('status')=='MOVING_CAMERA_SEQUENCE_VERIFIED' and report.get('counts',{}).get('images')==125, 'Complete verified sequence report required')
    checkpoint(root)
    files={}
    for folder in (WORK,VIEW,'data/'+CAPTURE,'renders/'+CAPTURE):
        for p in safe(root,folder,False).rglob('*'):
            if p.is_file():files[p.relative_to(root).as_posix()]=sha(safe(root,p.relative_to(root).as_posix()))
    files[RECEIPT]=sha(safe(root,RECEIPT))
    for rel,h in report['output_sha256'].items():require(files.get(rel)==h, 'Verified output changed before return: '+rel)
    for image in read(root,'data/'+CAPTURE+'/annotations.json')['images']:
        require(files.get(image['path'])==image['file']['sha256'], 'New image changed before return')
    for rel in files:require('failure' not in Path(rel).name,'Cannot package success containing failure files')
    with ZipFile(safe(root,RETURN,False),'x',compression=ZIP_DEFLATED) as z:
        for rel,h in sorted(files.items()):
            raw=safe(root,rel).read_bytes();require(digest(raw)==h,'Output changed while bundling');z.writestr(rel,raw)
        z.writestr('return_manifest.json',encoded({'schema':'dancemotion.return_manifest.v1','files':files,
            'prior_files_referenced_not_duplicated':read(HERE,'checkpoint.json')['files']}))
    with ZipFile(root/RETURN) as z:
        require(z.testzip() is None and set(z.namelist())==set(files)|{'return_manifest.json'},'Archive integrity failed')
        require(all(digest(z.read(rel))==h for rel,h in files.items()),'Archive bytes differ')
    checkpoint(root)
    return files


def run(root):
    guard(root);package_check();checkpoint(root)
    blender=shutil.which('blender');require(blender is not None,'Existing Blender executable not found')
    require('Blender 5.0.1' in subprocess.check_output([blender,'--version'],text=True),'Use accepted Blender 5.0.1')
    from dm58_install import install
    install(root);modules=bind(root)
    guard(root)
    safe(root,WORK,False).mkdir(parents=True,exist_ok=False);safe(root,VIEW,False).mkdir(parents=True,exist_ok=False)
    try:
        publish(safe(root,SCHEDULE,False),work_request(root));publish(safe(root,WORK+'/plan.json',False),plan(root))
        print('STEP58_REUSE_READY fixed_images=100 mobile_images=3 missing_mobile_images=22',flush=True)
        call(root,[blender,'--factory-startup','--disable-autoexec','-b','-t','2','--python-exit-code','1',
            '--python','tools/capture_step40/capture.py','--','--project',str(root),'--inspection-report',INSPECTION,
            '--output-name',CAPTURE,'--schedule',SCHEDULE,'--camera-request',REQUEST])
        call(root,[sys.executable,'-B','tools/capture_step40/verify.py','--project',str(root),'--output-name',CAPTURE])
        from dm58_verify import verify_batch
        verify_batch(root,modules)
        from dm58_index import joined_catalog,check_catalog
        from dm58_review import render_page
        catalog=joined_catalog(root,modules);counts,trace=check_catalog(root,catalog,modules)
        for name,value in [('observations',catalog.observations),('supervision',catalog.supervision),
             ('artifacts',{'schema':'dancemotion.artifact_registry.v1','items':catalog.assets}),('reader_trace',trace)]:
            publish(safe(root,WORK+'/'+name+'.json',False),value)
        publish(safe(root,VIEW+'/index.html',False),render_page(catalog,root,modules,trace))
        publish(safe(root,VIEW+'/review.js',False),safe(HERE,'review.js').read_bytes())
        print('STEP58_FIVE_VIEW_INDEX_WRITTEN observations=125 world_samples=25',flush=True)
        call(root,[sys.executable,'-B',HERE/'dm58_verify.py','--project',str(root)])
        checkpoint(root);return_packet(root)
        print('STEP58_RETURN_PACKAGE_CREATED '+str(root/RETURN),flush=True)
        print('Open '+str(root/VIEW/'index.html')+'; synchronized playback and visual quality remain operator checks.',flush=True)
    except BaseException as e:
        p=safe(root,WORK+'/failure.json',False)
        if not p.exists():publish(p,{'status':'STEP58_EXECUTION_FAILED','error_type':type(e).__name__,'error':str(e),
                                   'partial_outputs_preserved':True,'traceback':traceback.format_exc()})
        raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',default='.');a=p.parse_args()
    try:run(Path(a.project).expanduser().resolve())
    except Exception as e:print('STEP58_STOP: '+str(e),flush=True);raise
