"""Bounded three-image moving-camera qualification using the one shared renderer."""
from __future__ import annotations
import argparse,subprocess,sys,shutil,traceback
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from dm57_common import *

def guard(root):
    for rel in (WORK,VIEW,'data/'+CAPTURE,'renders/'+CAPTURE,RETURN):
        require(not safe(root,rel,False).exists(),'Output occupied; preserve it: '+rel)

def call(root,argv):
    print('STEP57_EXECUTE '+' '.join(map(str,argv)),flush=True)
    subprocess.run([str(x) for x in argv],cwd=root,check=True)

def return_packet(root):
    files={}
    for dirname in (WORK,VIEW,'data/'+CAPTURE,'renders/'+CAPTURE):
        for p in (root/dirname).rglob('*'):
            if p.is_file():files[p.relative_to(root).as_posix()]=sha(p)
    for rel in ('data/step57_camera_sampling_installation.json',):files[rel]=sha(safe(root,rel))
    # The original fixed RGB/recordings are already in prior returns, referenced by hash.
    with ZipFile(safe(root,RETURN,False),'x',compression=ZIP_DEFLATED) as z:
        for rel in sorted(files):z.write(safe(root,rel),rel)
        z.writestr('return_manifest.json',encoded({'schema':'dancemotion.return_manifest.v1','files':files,
                    'prior_files_referenced_not_duplicated':strict((HERE/'checkpoint.json').read_bytes())['files']}))
    with ZipFile(root/RETURN) as z:
        require(z.testzip() is None,'Archive CRC failure')
        require(all(digest(z.read(rel))==h for rel,h in files.items()),'Archive digest failure')
    return files

def run(root):
    guard(root);package_check();checkpoint(root)
    blender=shutil.which('blender');require(blender is not None,'Existing Blender executable not found')
    require('Blender 5.0.1' in subprocess.check_output([blender,'--version'],text=True),'Use accepted Blender 5.0.1')
    from dm57_install import install
    install(root)
    modules=bind(root);request=make_request(root);math_check=check_request_math(root,request,modules)
    guard(root)
    safe(root,WORK,False).mkdir(parents=True);safe(root,VIEW,False).mkdir(parents=True)
    try:
        publish(safe(root,REQUEST,False),request)
        publish(safe(root,WORK+'/plan.json',False),make_plan(math_check))
        print('STEP57_CAMERA_PATH_MATH_VERIFIED samples=25',flush=True)
        call(root,[blender,'--factory-startup','--disable-autoexec','-b','-t','2','--python-exit-code','1',
                   '--python','tools/capture_step40/capture.py','--','--project',str(root),'--inspection-report',REPORT,
                   '--output-name',CAPTURE,'--frames',','.join(map(str,FRAMES)),'--camera-request',REQUEST])
        call(root,[sys.executable,'-B','tools/capture_step40/verify.py','--project',str(root),'--output-name',CAPTURE])
        from dm57_index import build
        from dm57_review import render
        catalog=build(root,modules)
        for n,value in [('observations',catalog.observations),('supervision',catalog.supervision),
                        ('artifacts',{'schema':'dancemotion.artifact_registry.v1','items':catalog.assets})]:
            publish(safe(root,WORK+'/'+n+'.json',False),value)
        publish(safe(root,VIEW+'/index.html',False),render(catalog,root,modules))
        publish(safe(root,VIEW+'/review.js',False),(HERE/'review.js').read_bytes())
        call(root,[sys.executable,'-B',HERE/'dm57_verify.py','--project',str(root)])
        return_packet(root)
        print('STEP57_RETURN_PACKAGE_CREATED '+str(root/RETURN),flush=True)
        print('Open '+str(root/VIEW/'index.html')+'; three stills do not establish full moving-camera playback.',flush=True)
    except BaseException as e:
        p=safe(root,WORK+'/failure.json',False)
        if not p.exists():publish(p,{'status':'STEP57_EXECUTION_FAILED','error':str(e),'type':type(e).__name__,
                                   'partial_outputs_preserved':True,'traceback':traceback.format_exc()})
        raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',default='.');a=p.parse_args()
    try:run(Path(a.project).expanduser().resolve())
    except Exception as e:print('STEP57_STOP: '+str(e),flush=True);raise
