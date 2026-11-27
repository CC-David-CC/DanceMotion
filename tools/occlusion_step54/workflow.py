#!/usr/bin/env python3
"""Run an additive geometric observation pass against the accepted Step 53 captures."""
from __future__ import annotations
import argparse
import os
import shutil
import subprocess
from pathlib import Path
import sys
import traceback
from zipfile import ZipFile, ZIP_DEFLATED
from dm54_common import *
from dm54_binding import bind_inputs
from dm54_geometry import SEMANTICS


def unoccupied(root):
    for rel in (WORK,VIEW,RETURN):
        require(not safe(root,rel,False).exists(), 'Output occupied; preserve it: '+rel)


def execute(root, cmd):
    print('STEP54_EXECUTE '+' '.join(map(str,cmd)),flush=True)
    subprocess.run(list(map(str,cmd)),cwd=root,check=True,
                   env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONUNBUFFERED':'1'})


def archive_result(root, inputs):
    """Package evidence and original images under original paths; no .blend copy."""
    verify_package()
    report=strict(safe(root,WORK+'/report.json').read_bytes())
    require(report['status']=='GEOMETRIC_FIRST_SURFACE_VERIFIED', 'No verified observations to package')
    require(sha(safe(root,WORK+'/observations.json'))==report['observations_sha256'],'Observation file changed')
    require(sha(safe(root,VIEW+'/index.html'))==report['preview']['sha256'], 'Review page changed')
    require(sha(safe(root,VIEW+'/review.js'))==report['viewer_js_sha256'], 'Viewer changed')
    paths={p.relative_to(root).as_posix() for d in (WORK,VIEW) for p in (root/d).rglob('*') if p.is_file()}
    # Include source/report/annotation/PNG evidence; dependencies are represented by hashes.
    paths.update(rel for rel in inputs if rel.startswith(('data/','renders/')) and not rel.endswith('.blend'))
    require(not any(p.endswith('.blend') for p in paths),'Native scene should remain local')
    hashes={rel:sha(safe(root,rel)) for rel in sorted(paths)}
    recheck(root,inputs)
    dest=safe(root,RETURN,False)
    with ZipFile(dest,'x',compression=ZIP_DEFLATED) as z:
        for rel in sorted(paths):z.write(safe(root,rel),rel)
        z.writestr('return_manifest.json',encoded({'schema':'dancemotion.first_surface_return.v1',
                   'files':hashes,'native_blend_included':False,
                   'scope':'Complete three-sample evaluated meshes, 3840 ray observations, 36 unchanged original images'}))
    with ZipFile(dest) as z:
        require(len(z.namelist())==len(paths)+1 and z.testzip() is None,'Return ZIP integrity failed')
        for rel,digest in hashes.items():require(sha_bytes(z.read(rel))==digest,'Return ZIP digest differs')
    recheck(root,{**inputs,**hashes})
    return dest


def run(args):
    root=Path(args.project).expanduser().resolve()
    package=verify_package();unoccupied(root)
    modules,bundle,manifests,inputs=bind_inputs(root)
    blender=shutil.which('blender');require(blender is not None,'Existing Blender executable is required; no installation is performed')
    v=subprocess.run([blender,'--version'],check=True,capture_output=True,text=True).stdout
    require(v.splitlines()[0]=='Blender 5.0.1','Use the accepted Blender 5.0.1')
    print('STEP54_PREREQUISITES_CHECKED images=36 selected_frames=3 source_replacements=0',flush=True)
    if args.check_only:return
    # Tests exercise numeric boundaries and the real inherited source graph; no native evidence is claimed by them.
    execute(root,[sys.executable,'-B',HERE/'test_step54.py','--project',root])
    execute(root,[sys.executable,'-B',root/'tests/test_first_surface.py'])
    execute(root,[sys.executable,'-B',root/'tests/test_mesh_rays.py'])
    recheck(root,inputs);unoccupied(root)
    data=safe(root,WORK,False);view=safe(root,VIEW,False)
    data.mkdir(parents=True,exist_ok=False);view.mkdir(parents=True,exist_ok=False)
    try:
        plan={'schema':'dancemotion.first_surface_plan.v1','input_sha256':inputs,'source_frames':list(FRAMES),
              'people':bundle['plan']['ids'],'queries':3840,'existing_rgb_images':36,'new_rgb_images':0,
              'semantics':SEMANTICS,'package_sha256':package,
              'capture_annotations':{p:{'path':f'data/{m["output_name"]}/annotations.json',
                  'sha256':sha(safe(root,f'data/{m["output_name"]}/annotations.json'))} for p,m in manifests.items()},
              'writes_only':[WORK,VIEW,RETURN],'source_replacements':[]}
        publish(data/'plan.json',plan)
        execute(root,[blender,'--factory-startup','--disable-autoexec','-b','-t','2','--python-exit-code','1',
                      '--python',HERE/'dm54_native.py','--','--project',root])
        execute(root,[sys.executable,'-B',HERE/'dm54_verify.py','--project',root])
        archive=archive_result(root,inputs)
        print('STEP54_RETURN_PACKAGE_CREATED '+str(archive),flush=True)
        print('Open '+str(view/'index.html')+'; first-surface evidence is not anatomical visibility.',flush=True)
    except BaseException as e:
        f=data/'failure.json'
        if not f.exists():publish(f,{'status':'FIRST_SURFACE_WORKFLOW_STOPPED','error':str(e),
                                    'traceback':traceback.format_exc(),'partial_outputs_preserved':True})
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',default='.')
    p.add_argument('--check-only',action='store_true');run(p.parse_args())
if __name__=='__main__':
    try:main()
    except Exception as e:print('STEP54_STOP: '+str(e),flush=True);raise
